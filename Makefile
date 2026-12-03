#	SETTING COMPILER CONFIG + FLAGS
CC      := clang
CSTD    := -std=c23
WARN    := -Wall -Wextra -Wpedantic
DEFS    := -DQWEN25=1 -DQWEN_USE_BLAS
INC     := -Isrc
DEPS    := -MMD -MP

REL_FLAGS := -O3 -march=native -DNDEBUG -flto -fno-plt
DBG_FLAGS := -g -O0

UNAME := $(shell uname -s)
LDLIBS := -lopenblas -lm

CFLAGS_REL := $(CSTD) $(WARN) $(DEFS) $(INC) $(DEPS) $(REL_FLAGS)
CFLAGS_DBG := $(CSTD) $(WARN) $(DEFS) $(INC) $(DEPS) $(DBG_FLAGS)

BUILD   := build
# OBJ_REL := $(BUILD)/obj/release
# OBJ_DBG := $(BUILD)/obj/debug

LIB_SRC   := $(wildcard src/*.c)
TEST_SRC  := $(wildcard tests/*.c)

#------------------------------------
#	All obj files dumped by make will be in build/debug/** or build/release/**
#	All bins will be in build/**
#------------------------------------



LIB_OBJ_REL := $(patsubst src/%.c,$(BUILD)/make/release/%.o,$(LIB_SRC))
LIB_OBJ_DBG := $(patsubst src/%.c,$(BUILD)/make/debug/%.o,$(LIB_SRC))
TEST_OBJ    := $(patsubst tests/%.c,$(BUILD)/make/tests/%.o,$(TEST_SRC))
TEST_BIN    := $(patsubst tests/%.c,$(BUILD)/%,$(TEST_SRC))

.PHONY: all release debug tests clean
all: debug

release: $(BUILD)/main
debug:   $(BUILD)/main_debug
tests:   $(TEST_BIN)

# ---- link ----
$(BUILD)/main: $(BUILD)/main.o $(LIB_OBJ_REL)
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

