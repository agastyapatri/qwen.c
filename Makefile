
CC      := clang
CSTD    := -std=c23
WARN    := -Wall -Wextra -Wpedantic
DEFS    := -DQWEN25=1 -DQWEN_USE_BLAS -DTIME -D_DEFAULT_SOURCE  $(DEFINES)
INC     := -Isrc -I/usr/include/openblas 
DEPS    := -MMD -MP

REL_FLAGS := -O3 -march=native -DNDEBUG -flto -fno-plt -fno-math-errno -fno-trapping-math -fassociative-math -fno-signed-zeros -fopenmp
DBG_FLAGS := -g -O2 -fopenmp

UNAME := $(shell uname -s)
ifeq ($(UNAME),Darwin)
  LDLIBS := -framework Accelerate
else
  LDLIBS := -lopenblaso -lm -lpthread
endif

CFLAGS_REL := $(CSTD) $(WARN) $(DEFS) $(INC) $(DEPS) $(REL_FLAGS)
CFLAGS_DBG := $(CSTD) $(WARN) $(DEFS) $(INC) $(DEPS) $(DBG_FLAGS)

BUILD   := build
OBJ_REL := $(BUILD)/obj/release
OBJ_DBG := $(BUILD)/obj/debug

LIB_SRC   := $(wildcard src/*.c)
TEST_SRC  := $(wildcard tests/*.c)

LIB_OBJ_REL := $(patsubst src/%.c,$(OBJ_REL)/src/%.o,$(LIB_SRC))
LIB_OBJ_DBG := $(patsubst src/%.c,$(OBJ_DBG)/src/%.o,$(LIB_SRC))
TEST_OBJ    := $(patsubst tests/%.c,$(OBJ_DBG)/tests/%.o,$(TEST_SRC))
TEST_BIN    := $(patsubst tests/%.c,$(BUILD)/%,$(TEST_SRC))

.PHONY: all release debug tests bench clean
all: debug

release: $(BUILD)/qwen
debug:   $(BUILD)/main_debug
tests:   $(TEST_BIN)
bench:   $(BUILD)/bench

# ---- link ----
$(BUILD)/qwen: $(OBJ_REL)/main.o $(LIB_OBJ_REL)
	@mkdir -p $(@D)
	$(CC) $(REL_FLAGS) $^ $(LDLIBS) -o $@

$(BUILD)/bench: $(OBJ_REL)/bench/bench.o $(LIB_OBJ_REL)
	@mkdir -p $(@D)
	$(CC) $(REL_FLAGS) $^ $(LDLIBS) -o $@

$(BUILD)/main_debug: $(OBJ_DBG)/main.o $(LIB_OBJ_DBG)
	@mkdir -p $(@D)
	$(CC) $(DBG_FLAGS) $^ $(LDLIBS) -o $@

$(TEST_BIN): $(BUILD)/%: $(OBJ_DBG)/tests/%.o $(LIB_OBJ_DBG)
	@mkdir -p $(@D)
	$(CC) $(DBG_FLAGS) $^ $(LDLIBS) -o $@

# ---- compile ----
$(OBJ_REL)/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_REL) -c $< -o $@

$(OBJ_DBG)/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_DBG) -c $< -o $@

clean:
	rm -rf $(BUILD)

-include $(shell find $(BUILD)/obj -name '*.d' 2>/dev/null)
include $(shell find $(BUILD)/obj -name '*.d' 2>/dev/null)
