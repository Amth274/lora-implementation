CC := gcc
CFLAGS := -O3 -fPIC -Wall -Wextra -std=c11
LDFLAGS := -shared

SRC := c_lora/lora.c
OUT_DIR := build
OUT_LIB := $(OUT_DIR)/liblora.so

.PHONY: all clean

all: $(OUT_LIB)

$(OUT_LIB): $(SRC) c_lora/lora.h
	mkdir -p $(OUT_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $(OUT_LIB) $(SRC)

clean:
	rm -rf $(OUT_DIR)
