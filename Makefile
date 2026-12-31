CC      ?= gcc
AR      ?= ar
PREFIX  ?= /usr/local
DESTDIR ?=

UNAME_M := $(shell uname -m)
NATIVE   ?= 0
PORTABLE ?= 0

ifeq ($(PORTABLE),1)
  ARCH_FLAGS :=
else ifeq ($(NATIVE),1)
  ARCH_FLAGS := -march=native
else ifeq ($(UNAME_M),x86_64)
  ARCH_FLAGS := -march=x86-64-v2
else
  ARCH_FLAGS :=
endif

BASE_CFLAGS := -std=c11 -Wall -Wextra -Wpedantic -Wno-unused-parameter \
               -Iinclude -D_POSIX_C_SOURCE=200809L -D_GNU_SOURCE
OPT_CFLAGS  := -O3 $(ARCH_FLAGS) -flto=auto -fno-math-errno -fno-trapping-math
CFLAGS      ?= $(BASE_CFLAGS) $(OPT_CFLAGS)
LDFLAGS     ?= -lm -lpthread -flto=auto

CORE_SRCS := src/lfm3_gguf.c \
             src/lfm3_quant.c \
             src/lfm3_pool.c \
             src/lfm3_tokenizer.c \
             src/lfm3_lora.c \
             src/lfm3_model.c \
             src/lfm3_sampler.c \
             src/katsya_api.c

CORE_OBJS   := $(CORE_SRCS:src/%.c=build/%.o)
JSON_OBJ    := build/lfm3_json.o
SERVER_OBJ  := build/lfm3_server.o
AGENT_OBJ   := build/lfm3_agent.o
MAIN_OBJ    := build/main.o
AGMAIN_OBJ  := build/agent_main.o

LIB_STATIC  := build/libkatsya.a
TARGET      := build/katsya
AGENT_BIN   := build/katsya-agent
TEST_BIN    := build/test_unit
MODEL_TEST  := build/test_models
PC_FILE     := build/katsya.pc

.PHONY: all clean test test-models debug tsan install uninstall

all: $(LIB_STATIC) $(TARGET) $(AGENT_BIN) $(PC_FILE)

build:
	@mkdir -p build

build/%.o: src/%.c | build
	$(CC) $(CFLAGS) -c $< -o $@

$(LIB_STATIC): $(CORE_OBJS) | build
	$(AR) rcs $@ $^

$(TARGET): $(MAIN_OBJ) $(JSON_OBJ) $(SERVER_OBJ) $(LIB_STATIC) | build
	$(CC) $(CFLAGS) $(MAIN_OBJ) $(JSON_OBJ) $(SERVER_OBJ) $(LIB_STATIC) -o $@ $(LDFLAGS)
	@ls -lh $@

$(AGENT_BIN): $(AGMAIN_OBJ) $(JSON_OBJ) $(AGENT_OBJ) $(LIB_STATIC) | build
	$(CC) $(CFLAGS) $(AGMAIN_OBJ) $(JSON_OBJ) $(AGENT_OBJ) $(LIB_STATIC) -o $@ $(LDFLAGS)
	@ls -lh $@

$(PC_FILE): | build
	@printf 'prefix=%s\nexec_prefix=$${prefix}\nlibdir=$${exec_prefix}/lib\nincludedir=$${prefix}/include\n\nName: libkatsya\nDescription: Pure-C11 zero-dependency tiny-LLM inference engine with runtime GGUF LoRA\nVersion: 4.5.0\nLibs: -L$${libdir} -lkatsya -lm -lpthread\nCflags: -I$${includedir}\n' "$(PREFIX)" > $@

$(TEST_BIN): tests/test_unit.c $(JSON_OBJ) $(AGENT_OBJ) $(LIB_STATIC) | build
	$(CC) $(CFLAGS) tests/test_unit.c $(JSON_OBJ) $(AGENT_OBJ) $(LIB_STATIC) -o $@ $(LDFLAGS)

$(MODEL_TEST): tests/test_models.c $(LIB_STATIC) | build
	$(CC) $(CFLAGS) tests/test_models.c $(LIB_STATIC) -o $@ $(LDFLAGS)

test: $(TEST_BIN)
	./$(TEST_BIN)

test-models: $(MODEL_TEST)
	./$(MODEL_TEST)

debug: CFLAGS := $(BASE_CFLAGS) -O1 -g $(ARCH_FLAGS) -fsanitize=address,undefined
debug: LDFLAGS := -lm -lpthread -fsanitize=address,undefined
debug: clean $(TEST_BIN) $(TARGET) $(AGENT_BIN)
	./$(TEST_BIN)

tsan: CFLAGS := $(BASE_CFLAGS) -O1 -g $(ARCH_FLAGS) -fsanitize=thread
tsan: LDFLAGS := -lm -lpthread -fsanitize=thread
tsan: clean $(TEST_BIN)
	setarch $$(uname -m) -R ./$(TEST_BIN)

install: all
	install -d "$(DESTDIR)$(PREFIX)/bin" \
	           "$(DESTDIR)$(PREFIX)/lib" \
	           "$(DESTDIR)$(PREFIX)/lib/pkgconfig" \
	           "$(DESTDIR)$(PREFIX)/include"
	install -m 755 $(TARGET) "$(DESTDIR)$(PREFIX)/bin/katsya"
	install -m 755 $(AGENT_BIN) "$(DESTDIR)$(PREFIX)/bin/katsya-agent"
	install -m 644 $(LIB_STATIC) "$(DESTDIR)$(PREFIX)/lib/libkatsya.a"
	install -m 644 include/katsya.h "$(DESTDIR)$(PREFIX)/include/katsya.h"
	install -m 644 $(PC_FILE) "$(DESTDIR)$(PREFIX)/lib/pkgconfig/katsya.pc"

uninstall:
	rm -f "$(DESTDIR)$(PREFIX)/bin/katsya" \
	      "$(DESTDIR)$(PREFIX)/bin/katsya-agent" \
	      "$(DESTDIR)$(PREFIX)/lib/libkatsya.a" \
	      "$(DESTDIR)$(PREFIX)/include/katsya.h" \
	      "$(DESTDIR)$(PREFIX)/lib/pkgconfig/katsya.pc"

clean:
	rm -rf build
