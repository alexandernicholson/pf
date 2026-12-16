CC      ?= clang
CFLAGS  ?= -O3 -std=c11 -Wall -Wextra -mcpu=native
LDFLAGS ?= -lm

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
CFLAGS  += -DPF_PROXY
PROXY_OBJ = pf_proxy.o
LDFLAGS += -framework Foundation
ifndef PF_NO_METAL
CFLAGS  += -DPF_METAL
METAL_OBJ = pf_metal.o
LDFLAGS += -framework Metal
endif
ifndef PF_NO_ANE
CFLAGS  += -DPF_ANE
ANE_OBJ = pf_ane.o
LDFLAGS += -framework IOSurface
endif
endif

pf: pf.c unicode_tables.h $(METAL_OBJ) $(ANE_OBJ) $(PROXY_OBJ)
	$(CC) $(CFLAGS) -o $@ pf.c $(METAL_OBJ) $(ANE_OBJ) $(PROXY_OBJ) $(LDFLAGS)

pf_metal.o: pf_metal.m pf_metal.h
	$(CC) -O3 -fobjc-arc -Wall -Wextra -c -o $@ pf_metal.m

pf_ane.o: pf_ane.m pf_ane.h
	$(CC) -O3 -fobjc-arc -Wall -Wextra -c -o $@ pf_ane.m

pf_proxy.o: pf_proxy.m pf_proxy.h
	$(CC) -O3 -fobjc-arc -Wall -Wextra -c -o $@ pf_proxy.m

unicode_tables.h: gen_unicode.py
	python3 gen_unicode.py $@

setup:
	./scripts/setup.sh

clean:
	rm -f pf pf_metal.o pf_ane.o pf_proxy.o

.PHONY: clean setup
