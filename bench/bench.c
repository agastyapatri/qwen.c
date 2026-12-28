/*
BENCHMARKING HARNESS FOR qwen.c

	make bench
	./build/bench --label baseline
	(improve the engine)
	make bench
	./build/bench --label kv-cache --compare baseline

Each run prints a markdown report and saves it as bench/results/<label>.md. The raw numbers go
to bench/results/<label>.csv, which is what --compare reads.

WHAT IS MEASURED
1.	load:       time from nothing to a model that is ready to run, with the file already in the page cache
2.	context:    for prompts of 11 ... 512 tokens: TTFT, prefill tok/s, and the cost of decoding one more token
3.	generation: 11 prompt tokens + 128 greedy tokens. EOS is ignored so that the work is always the same
4.	breakdown:  where the time goes inside one forward pass
5.	memory:     peak RSS, and how much of it is private memory vs the mmaped file
6.	hardware:   read bandwidth and peak sgemm GFLOP/s, the ceilings for decode and prefill

WHEN THE ENGINE CHANGES
Everything that touches the engine's API is in the "ENGINE ADAPTER" section. Edit that section and nothing else.
The workload has to stay the same, or old reports stop being comparable with new ones.

Linux only: memory usage is read from /proc.
*/
#ifndef _GNU_SOURCE
#define _GNU_SOURCE		//	RTLD_NEXT
#endif
#include "qwen.h"
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif


static constexpr char MODEL_PATH[]  = "src/assets/model.safetensors";
static constexpr char RESULTS_DIR[] = "bench/results";
static constexpr i32  BENCH_MAX_SEQ_LEN = 1024;		//	capacity of the run state. Fixed, so that memory usage is comparable
static constexpr i32  MAX_REPS = 50;
static constexpr i32  MAX_GEN_REPS = 3;				//	the long generation runs take most of the time and vary the least
static constexpr i32  MAX_THREADS = 256;

//	"Hello, this is a test of the qwen tokenizer". Longer prompts repeat these tokens
static constexpr i32 PROMPT[] = {9707,11,419,374,264,1273,315,279,2804,16948,45958};
static constexpr i32 PROMPT_LEN = sizeof(PROMPT) / sizeof(PROMPT[0]);

static constexpr i32 CONTEXTS[]       = {11, 64, 128, 256, 512};
static constexpr i32 CONTEXTS_QUICK[] = {11, 64};
static constexpr i32 MAX_CONTEXTS     = sizeof(CONTEXTS) / sizeof(CONTEXTS[0]);
static constexpr i32 GEN_TOKENS       = 128;
static constexpr i32 GEN_TOKENS_QUICK = 32;
static constexpr i32 BREAKDOWN_CONTEXT       = 128;
static constexpr i32 BREAKDOWN_CONTEXT_QUICK = 64;


static f64 now(void){
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec + t.tv_nsec * 1e-9;
}



/*
========================================== ENGINE ADAPTER ==========================================
*/

//	Average bytes stored per weight. fp32 = 4, bf16 = 2, Q8_0 = 1.125, Q4_0 = 0.5625
static constexpr f64 BYTES_PER_WEIGHT = 4.0;

typedef struct {
	QWEN_ARENA arena;
	const u8* file_data;
	size_t file_size;
	QWEN_MODEL_METADATA metadata;
	QWEN model;
	QWEN_RUN_STATE run_state;
} ENGINE;


//	From nothing to a model that is ready to run
static QWEN_STATUS engine_load(ENGINE* e){
	QWEN_STATUS status = qwen_arena_init(&e->arena, 2*GiB);
	if(status != QWEN_OK)	return status;
	status = qwen_safetensors_open(MODEL_PATH, &e->file_data, &e->file_size);
	if(status != QWEN_OK)	return status;
	status = qwen_safetensors_read_metadata(e->file_data, e->file_size, &e->metadata, &e->arena);
	if(status != QWEN_OK)	return status;
	status = qwen_model_init(&e->model);
	if(status != QWEN_OK)	return status;
	status = qwen_model_load(&e->model, &e->metadata, &e->arena);
	if(status != QWEN_OK)	return status;
	return qwen_runstate_alloc(&e->run_state, &e->arena, BENCH_MAX_SEQ_LEN, NUM_HIDDEN_LAYERS, HIDDEN_SIZE, NUM_KV_HEADS, NUM_ATTENTION_HEADS, INTERMEDIATE_SIZE, VOCAB_SIZE, 64);
}


/*
Computes the logits that follow tokens[0 .. n_total).
The engine has already seen tokens[0 .. n_past): n_past = 0 is a prefill, n_past = n_total - 1 is one decode step.

Only tokens[n_past .. n_total) are run. The earlier ones are read from the KV cache.
*/
static QWEN_STATUS engine_forward(ENGINE* e, const i32* tokens, i32 n_past, i32 n_total){
	return qwen_forward(&e->model, &e->run_state, tokens + n_past, n_past, n_total - n_past, &e->arena);
}

static f32* engine_logits(ENGINE* e){
	return e->run_state.logits;
}

//	Non-greedy sampling. This is allowed to overwrite the logits
static i32 engine_sample(f32* logits, u64* seed){
	return sample_token(logits, VOCAB_SIZE, 0.9f, 40, 0.9f, seed);
}

static size_t engine_arena_bytes(const ENGINE* e){
	return e->arena.peak;
}

//	The names below exist in OpenBLAS only, so they are looked up at runtime
static void engine_set_threads(i32 n){
	void (*set)(int) = (void (*)(int))dlsym(RTLD_DEFAULT, "openblas_set_num_threads");
	if(set)	set(n);
	//	The call above does not reach the engine's own parallel loops
	#ifdef _OPENMP
	omp_set_num_threads(n);
	#endif
}

static i32 engine_get_threads(void){
	int (*get)(void) = (int (*)(void))dlsym(RTLD_DEFAULT, "openblas_get_num_threads");
	return get ? get() : 0;
}

/*
======================================== END OF ENGINE ADAPTER ========================================
*/



/*
BREAKDOWN OF A FORWARD PASS

The engine is not instrumented. Instead, this file defines its own cblas_sgemm and cblas_sgemv. The engine's calls
land here, get timed, and are passed on to the real BLAS. The matrix shape says which projection it is.

The time between two BLAS calls belongs to the engine's own loops, and the call that comes next says which ones:
everything right before the output projection is RoPE + attention, for instance.

This needs the projections to go through BLAS. Once they are replaced by custom kernels, use `perf record` instead.
*/
typedef enum {
	ZONE_ATTN_PROJ,
	ZONE_ATTN_SCORES,
	ZONE_MLP_PROJ,
	ZONE_MLP_ACT,
	ZONE_LM_HEAD,
	ZONE_OTHER,
	NUM_ZONES
} ZONE;

static const char* const ZONE_NAMES[NUM_ZONES] = {
	[ZONE_ATTN_PROJ]   = "Q, K, V, O projections (BLAS)",
	[ZONE_ATTN_SCORES] = "RoPE + attention scores + weighted sum",
	[ZONE_MLP_PROJ]    = "MLP gate, up, down projections (BLAS)",
	[ZONE_MLP_ACT]     = "SiLU + elementwise product",
	[ZONE_LM_HEAD]     = "LM head (BLAS)",
	[ZONE_OTHER]       = "RMSNorm, residual adds, embedding",
};

static const char* const ZONE_KEYS[NUM_ZONES] = {
	[ZONE_ATTN_PROJ]   = "attn_proj",
	[ZONE_ATTN_SCORES] = "attn_scores",
	[ZONE_MLP_PROJ]    = "mlp_proj",
	[ZONE_MLP_ACT]     = "mlp_act",
	[ZONE_LM_HEAD]     = "lm_head",
	[ZONE_OTHER]       = "other",
};

static struct {
	bool on;
	pthread_t thread;
	f64 zones[NUM_ZONES];
	f64 last_end;			//	when the previous BLAS call returned
	bool last_was_gate_up;
} PROF;

static bool prof_active(void){
	return PROF.on && pthread_equal(pthread_self(), PROF.thread);
}

//	A projection maps a vector of n_in floats to a vector of n_out floats
static void prof_blas_call(i32 n_out, i32 n_in, bool has_bias, f64 start, f64 end){
	ZONE call   = ZONE_ATTN_SCORES;		//	any other shape can only be attention written with BLAS
	ZONE before = ZONE_ATTN_SCORES;		//	the loops that ran before this call
	bool gate_up = false;

	if(n_out == VOCAB_SIZE){
		call = ZONE_LM_HEAD;
		before = ZONE_OTHER;
	}
	else if(n_in == HIDDEN_SIZE && n_out % INTERMEDIATE_SIZE == 0){
		call = ZONE_MLP_PROJ;
		before = PROF.last_was_gate_up ? ZONE_MLP_ACT : ZONE_OTHER;
		gate_up = true;
	}
	else if(n_in == INTERMEDIATE_SIZE && n_out == HIDDEN_SIZE){
		call = ZONE_MLP_PROJ;
		before = ZONE_MLP_ACT;
	}
	else if(n_in == HIDDEN_SIZE && has_bias){
		call = ZONE_ATTN_PROJ;			//	Q, K, V: the only projections with a bias
		before = ZONE_OTHER;
	}
	else if(n_in == HIDDEN_SIZE && n_out == HIDDEN_SIZE){
		call = ZONE_ATTN_PROJ;			//	O
	}
	PROF.zones[before] += start - PROF.last_end;
	PROF.zones[call]   += end - start;
	PROF.last_end = end;
	PROF.last_was_gate_up = gate_up;
}

static void* real_blas(const char* name){
	void* f = dlsym(RTLD_NEXT, name);
	if(!f){
		fprintf(stderr, "bench: %s not found in the BLAS library\n", name);
		exit(EXIT_FAILURE);
	}
	return f;
}

void cblas_sgemm(const enum CBLAS_ORDER order, const enum CBLAS_TRANSPOSE TransA, const enum CBLAS_TRANSPOSE TransB,
	const blasint M, const blasint N, const blasint K, const float alpha, const float* A, const blasint lda,
	const float* B, const blasint ldb, const float beta, float* C, const blasint ldc){
	static typeof(cblas_sgemm)* real = nullptr;
	if(!real)	real = (typeof(real))real_blas("cblas_sgemm");
	if(!prof_active()){
		real(order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
		return;
	}
	f64 start = now();
	real(order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
	prof_blas_call(N, K, beta != 0.0f, start, now());
}

void cblas_sgemv(const enum CBLAS_ORDER order, const enum CBLAS_TRANSPOSE trans, const blasint M, const blasint N,
	const float alpha, const float* A, const blasint lda, const float* x, const blasint incx,
	const float beta, float* y, const blasint incy){
	static typeof(cblas_sgemv)* real = nullptr;
	if(!real)	real = (typeof(real))real_blas("cblas_sgemv");
	if(!prof_active()){
		real(order, trans, M, N, alpha, A, lda, x, incx, beta, y, incy);
		return;
	}
	f64 start = now();
	real(order, trans, M, N, alpha, A, lda, x, incx, beta, y, incy);
	bool t = (trans == CblasTrans);
	prof_blas_call(t ? N : M, t ? M : N, beta != 0.0f, start, now());
}



/*
STATISTICS: the median is reported, because one slow outlier would move the mean.
*/
typedef struct { f64 median; f64 min; f64 max; } STATS;

static int cmp_f64(const void* a, const void* b){
	f64 x = *(const f64*)a, y = *(const f64*)b;
	return (x > y) - (x < y);
}

static STATS stats(f64* samples, i32 n){
	qsort(samples, n, sizeof(f64), cmp_f64);
	f64 median = (n % 2) ? samples[n/2] : 0.5 * (samples[n/2 - 1] + samples[n/2]);
	return (STATS){.median = median, .min = samples[0], .max = samples[n-1]};
}



/*
METRICS: every number that --compare can show. They are saved as "key,value" lines.
*/
typedef struct {
	char key[48];
	char name[80];
	const char* unit;
	bool higher_is_better;
	f64 value;
} METRIC;

typedef struct { char key[48]; char value[80]; } SAVED;

static METRIC METRICS[128];
static i32 NUM_METRICS = 0;

[[gnu::format(printf, 5, 6)]]
static void metric(const char* key, f64 value, const char* unit, bool higher_is_better, const char* name, ...){
	if(NUM_METRICS == (i32)(sizeof(METRICS) / sizeof(METRICS[0])))	return;
	METRIC* m = &METRICS[NUM_METRICS++];
	snprintf(m->key, sizeof(m->key), "%s", key);
	va_list args;
	va_start(args, name);
	vsnprintf(m->name, sizeof(m->name), name, args);
	va_end(args);
	m->unit = unit;
	m->higher_is_better = higher_is_better;
	m->value = value;
}

static i32 load_saved(const char* path, SAVED* out, i32 capacity){
	FILE* f = fopen(path, "r");
	if(!f)	return -1;
	i32 n = 0;
	while(n < capacity && fscanf(f, " %47[^,],%79[^\n]", out[n].key, out[n].value) == 2)
		n++;
	fclose(f);
	return n;
}

static const char* find_saved(const SAVED* saved, i32 n, const char* key){
	for(i32 i = 0; i < n; i++)
		if(strcmp(saved[i].key, key) == 0)	return saved[i].value;
	return nullptr;
}



//	Prints to the console and to the report
static FILE* REPORT = nullptr;

[[gnu::format(printf, 1, 2)]]
static void out(const char* format, ...){
	va_list args;
	va_start(args, format);
	vprintf(format, args);
	va_end(args);
	va_start(args, format);
	vfprintf(REPORT, format, args);
	va_end(args);
}



/*
SYSTEM INFORMATION
*/
typedef struct { f64 peak; f64 rss; f64 anon; f64 file; } MEMORY;	//	MiB

static MEMORY memory_usage(void){
	MEMORY m = {};
	FILE* f = fopen("/proc/self/status", "r");
	if(!f)	return m;
	char line[256];
	f64 kib = 0;
	while(fgets(line, sizeof(line), f)){
		if(sscanf(line, "VmHWM: %lf", &kib) == 1)	m.peak = kib / 1024;
		if(sscanf(line, "VmRSS: %lf", &kib) == 1)	m.rss  = kib / 1024;
		if(sscanf(line, "RssAnon: %lf", &kib) == 1)	m.anon = kib / 1024;
		if(sscanf(line, "RssFile: %lf", &kib) == 1)	m.file = kib / 1024;
	}
	fclose(f);
	return m;
}

static void strip_newline(char* s){
	s[strcspn(s, "\n")] = '\0';
}

static void cpu_name(char* buf, size_t size){
	snprintf(buf, size, "unknown");
	FILE* f = fopen("/proc/cpuinfo", "r");
	if(!f)	return;
	char line[256];
	while(fgets(line, sizeof(line), f)){
		char* value = strstr(line, ": ");
		if(strncmp(line, "model name", 10) == 0 && value){
			strip_newline(line);
			snprintf(buf, size, "%s", value + 2);
			break;
		}
	}
	fclose(f);
}

static void first_line_of(FILE* f, char* buf, size_t size){
	snprintf(buf, size, "unknown");
	char line[128];
	if(f && fgets(line, sizeof(line), f)){
		strip_newline(line);
		snprintf(buf, size, "%s", line);
	}
}

//	Reads the whole file once, so that the load time does not depend on whether it was in the page cache
static bool warm_page_cache(const char* path){
	i32 fd = open(path, O_RDONLY);
	if(fd == -1)	return false;
	static u8 buf[1 << 20];
	ssize_t n = 0;
	while((n = read(fd, buf, sizeof(buf))) > 0);
	close(fd);
	return n == 0;
}



/*
HARDWARE LIMITS

-	Decode has to read every weight once per token, so it cannot be faster than bandwidth / size of the weights.
-	Prefill is mostly sgemm, so it cannot be faster than the best sgemm rate / GFLOP per token.
*/
typedef struct { const u64* data; size_t n; u64 sum; } READ_JOB;

static void* read_job(void* arg){
	READ_JOB* job = arg;
	u64 sum = 0;
	for(size_t i = 0; i < job->n; i++)
		sum += job->data[i];
	job->sum = sum;
	return nullptr;
}

//	GB/s when reading 1 GiB with n_threads threads. Best of 5
static f64 read_bandwidth(i32 n_threads){
	const size_t size = 1*GiB;
	u64* data = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if(data == MAP_FAILED)	return 0;
	madvise(data, size, MADV_HUGEPAGE);
	memset(data, 1, size);		//	untouched pages all map to the same page of zeros

	static pthread_t threads[MAX_THREADS];
	static READ_JOB jobs[MAX_THREADS];
	const size_t chunk = size / sizeof(u64) / n_threads;
	f64 best = 0;
	volatile u64 sink = 0;		//	keeps the compiler from removing the reads
	for(i32 rep = 0; rep < 5; rep++){
		i32 started = 0;
		f64 start = now();
		for(i32 i = 0; i < n_threads; i++){
			jobs[i] = (READ_JOB){.data = data + i*chunk, .n = chunk};
			if(pthread_create(&threads[i], nullptr, read_job, &jobs[i]) != 0)	break;
			started++;
		}
		for(i32 i = 0; i < started; i++){
			pthread_join(threads[i], nullptr);
			sink += jobs[i].sum;
		}
		f64 rate = started * chunk * sizeof(u64) / (now() - start) / 1e9;
		if(rate > best)	best = rate;
	}
	munmap(data, size);
	return best;
}

//	GFLOP/s of a 2048 x 2048 sgemm. Best of 5
static f64 sgemm_peak(void){
	const i32 n = 2048;
	f32* a = malloc(3 * (size_t)n * n * sizeof(f32));
	if(!a)	return 0;
	f32* b = a + (size_t)n*n;
	f32* c = b + (size_t)n*n;
	for(size_t i = 0; i < 3 * (size_t)n * n; i++)
		a[i] = (i % 7) * 0.25f;
	f64 best = 0;
	for(i32 rep = 0; rep < 5; rep++){
		f64 start = now();
		cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0f, a, n, b, n, 0.0f, c, n);
		f64 rate = 2.0 * n * n * n / (now() - start) / 1e9;
		if(rate > best)	best = rate;
	}
	free(a);
	return best;
}

//	Number of weights that take part in a forward pass, without the norms and biases, which are negligible
static f64 layer_weights(void){
	const f64 kv_dim = NUM_KV_HEADS * 64;
	return NUM_HIDDEN_LAYERS * (2.0*HIDDEN_SIZE*HIDDEN_SIZE + 2.0*HIDDEN_SIZE*kv_dim + 3.0*HIDDEN_SIZE*INTERMEDIATE_SIZE);
}

static f64 lm_head_weights(void){
	return (f64)VOCAB_SIZE * HIDDEN_SIZE;
}

//	Matrix products only. Every weight is one multiply + one add, and the LM head runs for the last token only
static f64 prefill_gflop(i32 n_tokens){
	return 2.0 * (layer_weights() * n_tokens + lm_head_weights()) / 1e9;
}



/*
WORKLOADS
*/
typedef struct { i32 context; STATS prefill; STATS ttft; STATS decode; } CONTEXT_RESULT;	//	seconds
typedef struct { STATS ttft; STATS decode_tps; STATS total; bool deterministic; } GEN_RESULT;

static void fill_prompt(i32* tokens, i32 n){
	for(i32 i = 0; i < n; i++)
		tokens[i] = PROMPT[i % PROMPT_LEN];
}

/*
Prefills a prompt of n_context tokens `reps` times, then decodes `reps` more tokens one by one.
*/
static QWEN_STATUS bench_context(ENGINE* e, i32 n_context, i32 reps, CONTEXT_RESULT* result){
	i32 tokens[BENCH_MAX_SEQ_LEN];
	f64 prefill[MAX_REPS], ttft[MAX_REPS], decode[MAX_REPS];
	fill_prompt(tokens, n_context);

	i32 next = 0;
	for(i32 r = 0; r < reps; r++){
		f64 t0 = now();
		QWEN_STATUS status = engine_forward(e, tokens, 0, n_context);
		if(status != QWEN_OK)	return status;
		f64 t1 = now();
		next = argmax(engine_logits(e), VOCAB_SIZE);
		ttft[r]    = now() - t0;
		prefill[r] = t1 - t0;
	}

	i32 n = n_context;
	for(i32 r = 0; r < reps; r++){
		tokens[n++] = next;
		f64 t0 = now();
		QWEN_STATUS status = engine_forward(e, tokens, n - 1, n);
		if(status != QWEN_OK)	return status;
		next = argmax(engine_logits(e), VOCAB_SIZE);
		decode[r] = now() - t0;
	}
	*result = (CONTEXT_RESULT){
		.context = n_context,
		.prefill = stats(prefill, reps),
		.ttft    = stats(ttft, reps),
		.decode  = stats(decode, reps),
	};
	return QWEN_OK;
}

/*
Greedy generation of n_gen tokens. generated[] receives the tokens of the first repetition.
*/
static QWEN_STATUS bench_generation(ENGINE* e, i32 n_gen, i32 reps, i32* generated, GEN_RESULT* result){
	i32 tokens[BENCH_MAX_SEQ_LEN];
	f64 ttft[MAX_REPS], decode_tps[MAX_REPS], total[MAX_REPS];
	fill_prompt(tokens, PROMPT_LEN);
	result->deterministic = true;

	for(i32 r = 0; r < reps; r++){
		fprintf(stderr, "bench: generation, run %d of %d\n", r + 1, reps);
		i32 n = PROMPT_LEN;
		f64 t0 = now();
		QWEN_STATUS status = engine_forward(e, tokens, 0, n);
		if(status != QWEN_OK)	return status;
		tokens[n++] = argmax(engine_logits(e), VOCAB_SIZE);
		f64 t1 = now();
		for(i32 i = 1; i < n_gen; i++){
			status = engine_forward(e, tokens, n - 1, n);
			if(status != QWEN_OK)	return status;
			tokens[n++] = argmax(engine_logits(e), VOCAB_SIZE);
		}
		f64 t2 = now();
		ttft[r]       = t1 - t0;
		decode_tps[r] = (n_gen - 1) / (t2 - t1);
		total[r]      = t2 - t0;

		if(r == 0)
			memcpy(generated, tokens + PROMPT_LEN, n_gen * sizeof(i32));
		else if(memcmp(generated, tokens + PROMPT_LEN, n_gen * sizeof(i32)) != 0)
			result->deterministic = false;
	}
	result->ttft       = stats(ttft, reps);
	result->decode_tps = stats(decode_tps, reps);
	result->total      = stats(total, reps);
	return QWEN_OK;
}

static QWEN_STATUS bench_sampling(ENGINE* e, i32 reps, STATS* result){
	f32* copy = malloc(VOCAB_SIZE * sizeof(f32));
	if(!copy)	QWEN_FAIL(QWEN_ALLOC_ERROR, "malloc failed");
	f64 samples[MAX_REPS];
	u64 seed = 4096;
	volatile i32 sink = 0;
	for(i32 r = 0; r < reps; r++){
		memcpy(copy, engine_logits(e), VOCAB_SIZE * sizeof(f32));
		f64 start = now();
		sink = engine_sample(copy, &seed);
		samples[r] = now() - start;
	}
	(void)sink;
	*result = stats(samples, reps);
	free(copy);
	return QWEN_OK;
}

//	Seconds per zone, averaged over `reps` passes
static QWEN_STATUS bench_breakdown(ENGINE* e, const i32* tokens, i32 n_past, i32 n_total, i32 reps, f64 zones[NUM_ZONES]){
	memset(PROF.zones, 0, sizeof(PROF.zones));
	PROF.thread = pthread_self();
	for(i32 r = 0; r < reps; r++){
		PROF.last_was_gate_up = false;
		PROF.last_end = now();
		PROF.on = true;
		QWEN_STATUS status = engine_forward(e, tokens, n_past, n_total);
		PROF.on = false;
		if(status != QWEN_OK)	return status;
		PROF.zones[ZONE_OTHER] += now() - PROF.last_end;
	}
	for(i32 z = 0; z < NUM_ZONES; z++)
		zones[z] = PROF.zones[z] / reps;
	return QWEN_OK;
}



static void print_comparison(const char* label, const char* old_label, const SAVED* saved, i32 num_saved, i32 threads, const char* token_hash){
	out("\n## Before and after: %s → %s\n\n", old_label, label);
	const char* old_threads = find_saved(saved, num_saved, "threads");
	if(old_threads && atoi(old_threads) != threads)
		out("**Different thread counts:** %s before, %d now.\n\n", old_threads, threads);

	out("| Metric | Before | After | Improvement |\n|---|---:|---:|---:|\n");
	for(i32 i = 0; i < NUM_METRICS; i++){
		const METRIC* m = &METRICS[i];
		const char* old = find_saved(saved, num_saved, m->key);
		if(!old)	continue;
		f64 before = atof(old);
		if(before <= 0 || m->value <= 0)	continue;
		f64 gain = m->higher_is_better ? m->value / before : before / m->value;
		out("| %s | %.2f %s | %.2f %s | %.2fx |\n", m->name, before, m->unit, m->value, m->unit, gain);
	}
	out("\nAbove 1x is better, below 1x is worse. Differences smaller than the min-max spread of the runs are noise.\n");

	char hash_key[48];
	snprintf(hash_key, sizeof(hash_key), "%s", token_hash);
	char* separator = strchr(hash_key, ',');
	if(!separator)	return;
	*separator = '\0';
	const char* old_hash = find_saved(saved, num_saved, hash_key);
	if(old_hash)
		out("\n%s\n", strcmp(old_hash, separator + 1) == 0
			? "Greedy output: **identical** to the previous run."
			: "Greedy output: **DIFFERENT** from the previous run. Quantization can cause this. A KV cache or threading should not, except for a rare near-tie.");
}



int main(int argc, char* argv[]){
	char* help = "";
	const char* label = "";
	const char* compare = "";
	i32 threads = 1;
	i32 reps = 5;
	bool quick = false;
	QWEN_OPTION options[] = {
		{.short_name = 'h', .long_name = "help",    .dtype = ARG_STR,  .help = "Print the usage of the benchmark", .target = &help},
		{.short_name = 'l', .long_name = "label",   .dtype = ARG_STR,  .help = "Name of this run, default = date + commit", .target = &label},
		{.short_name = 'c', .long_name = "compare", .dtype = ARG_STR,  .help = "Label of an earlier run to compare with", .target = &compare},
		{.short_name = 't', .long_name = "threads", .dtype = ARG_INT,  .help = "Number of threads, for BLAS and the engine's own loops, default = 1", .target = &threads},
		{.short_name = 'r', .long_name = "reps",    .dtype = ARG_INT,  .help = "Repetitions of each measurement, default = 5", .target = &reps},
		{.short_name = 'q', .long_name = "quick",   .dtype = ARG_BOOL, .help = "Small workload, to check that everything works", .target = &quick},
	};
	constexpr i32 arg_count = (i32)(sizeof(options) / sizeof(options[0]));
	if(QWEN_ARGPARSE(argc, argv, options, arg_count) != QWEN_OK){
		QWEN_USAGE(options, arg_count);
		return EXIT_FAILURE;
	}
	if(reps < 1 || reps > MAX_REPS || threads < 1 || threads > MAX_THREADS){
		fprintf(stderr, "bench: reps must be in [1, %d] and threads in [1, %d]\n", MAX_REPS, MAX_THREADS);
		return EXIT_FAILURE;
	}

	/*
	Everything that can go wrong with files is checked first. A full run takes minutes.
	*/
	char commit[128], date[32], default_label[192];
	FILE* git = popen("git describe --always --dirty --exclude='*' 2>/dev/null", "r");
	first_line_of(git, commit, sizeof(commit));
	if(git)	pclose(git);
	time_t t = time(nullptr);
	strftime(date, sizeof(date), "%Y-%m-%d %H:%M:%S", localtime(&t));
	if(!label[0]){
		char stamp[32];
		strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", localtime(&t));
		snprintf(default_label, sizeof(default_label), "%s-%s", stamp, commit);
		label = default_label;
	}
	if(strchr(label, '/') || strchr(compare, '/')){
		fprintf(stderr, "bench: a label is a name, not a path\n");
		return EXIT_FAILURE;
	}

	static SAVED saved[256];
	i32 num_saved = 0;
	char path[512];
	if(compare[0]){
		snprintf(path, sizeof(path), "%s/%s.csv", RESULTS_DIR, compare);
		num_saved = load_saved(path, saved, 256);
		if(num_saved < 1){
			fprintf(stderr, "bench: cannot read %s\n", path);
			return EXIT_FAILURE;
		}
	}
	if(mkdir(RESULTS_DIR, 0755) != 0 && errno != EEXIST){
		fprintf(stderr, "bench: cannot create %s: %s. Run this from the root of the project\n", RESULTS_DIR, strerror(errno));
		return EXIT_FAILURE;
	}
	snprintf(path, sizeof(path), "%s/%s.csv", RESULTS_DIR, label);
	if(access(path, F_OK) == 0){
		fprintf(stderr, "bench: %s already exists. Pick another --label, or delete it\n", path);
		return EXIT_FAILURE;
	}
	if(!warm_page_cache(MODEL_PATH)){
		fprintf(stderr, "bench: cannot read %s\n", MODEL_PATH);
		return EXIT_FAILURE;
	}


	/*
	MEASURING. Progress goes to stderr, so stdout has nothing but the report.
	*/
	engine_set_threads(threads);
	const i32 actual_threads = engine_get_threads();
	if(actual_threads != threads)
		fprintf(stderr, "bench: asked for %d threads, BLAS reports %d\n", threads, actual_threads);

	fprintf(stderr, "bench: loading the model\n");
	static ENGINE engine;
	f64 start = now();
	if(engine_load(&engine) != QWEN_OK)	return EXIT_FAILURE;
	const f64 load_time = now() - start;
	const MEMORY memory_loaded = memory_usage();

	//	The first pass is not part of any other result. It pays for page faults, for BLAS starting up, etc.
	i32 tokens[BENCH_MAX_SEQ_LEN];
	fill_prompt(tokens, BENCH_MAX_SEQ_LEN);
	start = now();
	if(engine_forward(&engine, tokens, 0, PROMPT_LEN) != QWEN_OK)	return EXIT_FAILURE;
	const f64 first_pass = now() - start;

	const i32* contexts    = quick ? CONTEXTS_QUICK : CONTEXTS;
	const i32 num_contexts = quick ? (i32)(sizeof(CONTEXTS_QUICK) / sizeof(CONTEXTS_QUICK[0])) : MAX_CONTEXTS;
	CONTEXT_RESULT results[MAX_CONTEXTS];
	for(i32 i = 0; i < num_contexts; i++){
		fprintf(stderr, "bench: prefill and decode at %d tokens\n", contexts[i]);
		if(bench_context(&engine, contexts[i], reps, &results[i]) != QWEN_OK)	return EXIT_FAILURE;
	}

	const i32 n_gen = quick ? GEN_TOKENS_QUICK : GEN_TOKENS;
	i32 generated[GEN_TOKENS];
	const i32 gen_reps = reps < MAX_GEN_REPS ? reps : MAX_GEN_REPS;
	GEN_RESULT gen = {};
	if(bench_generation(&engine, n_gen, gen_reps, generated, &gen) != QWEN_OK)	return EXIT_FAILURE;

	fprintf(stderr, "bench: sampling and breakdown\n");
	STATS sampling = {};
	if(bench_sampling(&engine, reps, &sampling) != QWEN_OK)	return EXIT_FAILURE;

	//	The first of these passes also fills the KV cache for the second, once there is one
	const i32 n_break = quick ? BREAKDOWN_CONTEXT_QUICK : BREAKDOWN_CONTEXT;
	f64 zones_prefill[NUM_ZONES], zones_decode[NUM_ZONES];
	if(bench_breakdown(&engine, tokens, 0, n_break, reps, zones_prefill) != QWEN_OK)	return EXIT_FAILURE;
	if(bench_breakdown(&engine, tokens, n_break, n_break + 1, reps, zones_decode) != QWEN_OK)	return EXIT_FAILURE;

	//	Memory is read before the hardware tests, because those allocate buffers of their own
	const MEMORY memory = memory_usage();

	fprintf(stderr, "bench: hardware limits\n");
	const f64 bandwidth = read_bandwidth(threads);
	const f64 peak = sgemm_peak();
	const f64 bytes_per_token = (layer_weights() + lm_head_weights()) * BYTES_PER_WEIGHT;
	const f64 decode_ceiling = bandwidth * 1e9 / bytes_per_token;


	/*
	REPORTING
	*/
	char report_path[512];
	snprintf(report_path, sizeof(report_path), "%s/%s.md", RESULTS_DIR, label);
	REPORT = fopen(report_path, "w");
	FILE* csv = fopen(path, "w");
	if(!REPORT || !csv){
		fprintf(stderr, "bench: cannot write to %s\n", RESULTS_DIR);
		return EXIT_FAILURE;
	}

	char cpu[128], governor[128];
	cpu_name(cpu, sizeof(cpu));
	FILE* governor_file = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", "r");
	first_line_of(governor_file, governor, sizeof(governor));
	if(governor_file)	fclose(governor_file);
	char* (*blas_config)(void) = (char* (*)(void))dlsym(RTLD_DEFAULT, "openblas_get_config");

	out("# qwen.c benchmark: %s\n\n", label);
	out("- **Date:** %s\n", date);
	out("- **Commit:** %s\n", commit);
	out("- **CPU:** %s, governor: %s\n", cpu, governor);
	out("- **BLAS:** %s\n", blas_config ? blas_config() : "unknown");
	out("- **Compiler:** %s\n", __VERSION__);
	out("- **Threads:** %d\n", actual_threads);
	out("- **Repetitions:** %d. Values are medians, with (min - max)\n", reps);

	char key[48];
	out("\n## Speed by context length\n\n");
	out("| Prompt tokens | TTFT (ms) | Prefill (tok/s) | Prefill, %% of sgemm peak | Decode (ms/token) | Decode (tok/s) | Decode, %% of ceiling |\n");
	out("|---:|---:|---:|---:|---:|---:|---:|\n");
	for(i32 i = 0; i < num_contexts; i++){
		const CONTEXT_RESULT* r = &results[i];
		const i32 n = r->context;
		out("| %d | %.1f (%.1f - %.1f) | %.2f | %.0f%% | %.1f (%.1f - %.1f) | %.2f | %.0f%% |\n", n,
			r->ttft.median * 1e3, r->ttft.min * 1e3, r->ttft.max * 1e3,
			n / r->prefill.median,
			100 * prefill_gflop(n) / r->prefill.median / peak,
			r->decode.median * 1e3, r->decode.min * 1e3, r->decode.max * 1e3,
			1 / r->decode.median,
			100 / r->decode.median / decode_ceiling);
	}
	for(i32 i = 0; i < num_contexts; i++){
		snprintf(key, sizeof(key), "ttft_ms_%d", results[i].context);
		metric(key, results[i].ttft.median * 1e3, "ms", false, "TTFT, %d-token prompt", results[i].context);
	}
	for(i32 i = 0; i < num_contexts; i++){
		snprintf(key, sizeof(key), "prefill_tps_%d", results[i].context);
		metric(key, results[i].context / results[i].prefill.median, "tok/s", true, "Prefill, %d-token prompt", results[i].context);
	}
	for(i32 i = 0; i < num_contexts; i++){
		snprintf(key, sizeof(key), "decode_ms_%d", results[i].context);
		metric(key, results[i].decode.median * 1e3, "ms/token", false, "Decode at context %d", results[i].context);
	}

	//	FNV-1a hash of the generated tokens
	u64 hash = 14695981039346656037ull;
	for(i32 i = 0; i < n_gen; i++)
		hash = (hash ^ (u32)generated[i]) * 1099511628211ull;
	char token_hash[80];
	snprintf(token_hash, sizeof(token_hash), "tokens_hash_%d,%016llx", n_gen, (unsigned long long)hash);

	out("\n## Generation: %d prompt tokens + %d generated, greedy\n\n", PROMPT_LEN, n_gen);
	out("Repetitions: %d.\n\n", gen_reps);
	out("| Metric | Value |\n|---|---:|\n");
	out("| TTFT | %.1f ms (%.1f - %.1f) |\n", gen.ttft.median * 1e3, gen.ttft.min * 1e3, gen.ttft.max * 1e3);
	out("| Decode | %.2f tok/s (%.2f - %.2f) |\n", gen.decode_tps.median, gen.decode_tps.min, gen.decode_tps.max);
	out("| Total time | %.2f s (%.2f - %.2f) |\n", gen.total.median, gen.total.min, gen.total.max);
	out("| One sampling step (temp 0.9, top-k 40, top-p 0.9), not included above | %.2f ms |\n", sampling.median * 1e3);
	out("\nToken hash: `%016llx`. First tokens:", (unsigned long long)hash);
	for(i32 i = 0; i < 16; i++)
		out(" %d", generated[i]);
	out("\n");
	if(!gen.deterministic)
		out("\n**The repetitions did not all generate the same tokens.**\n");
	snprintf(key, sizeof(key), "gen_decode_tps_%d", n_gen);
	metric(key, gen.decode_tps.median, "tok/s", true, "Generation, %d tokens: decode", n_gen);
	snprintf(key, sizeof(key), "gen_total_s_%d", n_gen);
	metric(key, gen.total.median, "s", false, "Generation, %d tokens: total time", n_gen);
	metric("sampling_ms", sampling.median * 1e3, "ms", false, "Sampling step");

	f64 total_prefill = 0, total_decode = 0;
	for(i32 z = 0; z < NUM_ZONES; z++){
		total_prefill += zones_prefill[z];
		total_decode  += zones_decode[z];
	}
	out("\n## Where the time goes, context %d\n\n", n_break);
	out("| Part | Prefill (ms) | Share | One decode step (ms) | Share |\n|---|---:|---:|---:|---:|\n");
	for(i32 z = 0; z < NUM_ZONES; z++){
		out("| %s | %.2f | %.1f%% | %.2f | %.1f%% |\n", ZONE_NAMES[z],
			zones_prefill[z] * 1e3, 100 * zones_prefill[z] / total_prefill,
			zones_decode[z] * 1e3, 100 * zones_decode[z] / total_decode);
		snprintf(key, sizeof(key), "part_%s_ms_%d", ZONE_KEYS[z], n_break);
		metric(key, zones_prefill[z] * 1e3, "ms", false, "Prefill %d: %s", n_break, ZONE_NAMES[z]);
	}
	for(i32 z = 0; z < NUM_ZONES; z++){
		snprintf(key, sizeof(key), "step_%s_ms_%d", ZONE_KEYS[z], n_break);
		metric(key, zones_decode[z] * 1e3, "ms", false, "Decode step at %d: %s", n_break, ZONE_NAMES[z]);
	}

	out("\n## Memory and load time\n\n");
	out("| Metric | Value |\n|---|---:|\n");
	out("| Load time, file in the page cache | %.0f ms |\n", load_time * 1e3);
	out("| First forward pass after loading, %d tokens | %.0f ms |\n", PROMPT_LEN, first_pass * 1e3);
	out("| Peak RSS | %.0f MiB |\n", memory.peak);
	out("| RSS after loading | %.0f MiB |\n", memory_loaded.rss);
	out("| RSS after the benchmark | %.0f MiB |\n", memory.rss);
	out("| - private memory: weights, buffers | %.0f MiB |\n", memory.anon);
	out("| - file pages: mmaped safetensors, libraries | %.0f MiB |\n", memory.file);
	out("| Arena, peak | %.0f MiB |\n", engine_arena_bytes(&engine) / (f64)MiB);
	metric("load_ms", load_time * 1e3, "ms", false, "Load time");
	metric("first_pass_ms", first_pass * 1e3, "ms", false, "First forward pass");
	metric("peak_rss_mib", memory.peak, "MiB", false, "Peak RSS");
	metric("anon_mib", memory.anon, "MiB", false, "Private memory");

	out("\n## Hardware limits, %d thread%s\n\n", threads, threads == 1 ? "" : "s");
	out("| Metric | Value |\n|---|---:|\n");
	out("| Memory read bandwidth | %.1f GB/s |\n", bandwidth);
	out("| Weights read per token | %.2f GB |\n", bytes_per_token / 1e9);
	out("| Decode ceiling: bandwidth / weights | %.1f tok/s |\n", decode_ceiling);
	out("| Peak sgemm | %.1f GFLOP/s |\n", peak);
	metric("bandwidth_gbs", bandwidth, "GB/s", true, "Hardware: read bandwidth");
	metric("sgemm_gflops", peak, "GFLOP/s", true, "Hardware: peak sgemm");

	if(compare[0])
		print_comparison(label, compare, saved, num_saved, actual_threads, token_hash);


	fprintf(csv, "label,%s\ncommit,%s\nthreads,%d\nreps,%d\n%s\n", label, commit, actual_threads, reps, token_hash);
	for(i32 i = 0; i < NUM_METRICS; i++)
		fprintf(csv, "%s,%.6f\n", METRICS[i].key, METRICS[i].value);
	bool saved_ok = !ferror(csv) && !ferror(REPORT);
	if(fclose(csv) != 0)	saved_ok = false;
	if(fclose(REPORT) != 0)	saved_ok = false;
	if(!saved_ok){
		fprintf(stderr, "bench: writing the results failed\n");
		return EXIT_FAILURE;
	}
	fprintf(stderr, "\nbench: saved %s and %s\n", report_path, path);

	if(qwen_safetensors_close(engine.file_data, engine.file_size) != QWEN_OK)	return EXIT_FAILURE;
	if(qwen_arena_destroy(&engine.arena) != QWEN_OK)	return EXIT_FAILURE;
	return EXIT_SUCCESS;
}

