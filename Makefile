CC      := gcc
CFLAGS  := -std=c11 -O3 -march=native -flto=auto -fno-math-errno -fno-trapping-math \
           -Wall -Wextra -Wno-unused-parameter -Iinclude -D_POSIX_C_SOURCE=200809L -D_GNU_SOURCE
LDFLAGS := -lm -lpthread -flto=auto

SRCS := src/lfm3_gguf.c \
        src/lfm3_quant.c \
        src/lfm3_pool.c \
        src/lfm3_tokenizer.c \
        src/lfm3_model.c \
        src/lfm3_sampler.c \
        src/lfm3_agent.c \
        src/lfm3_server.c \
        src/main.c

LIB_SRCS := $(filter-out src/main.c,$(SRCS))
OBJS     := $(SRCS:src/%.c=build/%.o)
LIB_OBJS := $(LIB_SRCS:src/%.c=build/%.o)

TARGET   := build/katsya
TEST_BIN := build/test_unit

.PHONY: all clean test bench debug

all: $(TARGET)

build:
	@mkdir -p build

build/%.o: src/%.c | build
	$(CC) $(CFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)
	@ls -lh $@

$(TEST_BIN): tests/test_unit.c $(LIB_OBJS) | build
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

test: $(TEST_BIN)
	./$(TEST_BIN)

debug: CFLAGS := -std=c11 -O1 -g -march=native -fsanitize=address,undefined -Wall -Wextra -Wno-unused-parameter -Iinclude -D_POSIX_C_SOURCE=200809L -D_GNU_SOURCE
debug: LDFLAGS := -lm -lpthread -fsanitize=address,undefined
debug: clean $(TEST_BIN) $(TARGET)

clean:
	rm -rf build
