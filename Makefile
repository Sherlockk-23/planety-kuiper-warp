# Standalone Makefile for Planet Y Hybrid Symplectic/IAS15 Ensemble Suite
# Requires a C99 compiler and REBOUND >= 4.x / 5.x headers & shared/static library
# (set REBOUND_INC and REBOUND_LIB to your local REBOUND build).
CC          ?= cc
CFLAGS      ?= -O3 -std=c99 -D_GNU_SOURCE -Wall -Wno-unused-result
REBOUND_INC ?= /usr/local/include
REBOUND_LIB ?= -L/usr/local/lib -lrebound
LIBS        := $(REBOUND_LIB) -lm
ifeq ($(shell uname),Linux)
LIBS        += -lrt -lpthread
endif

SVE         ?= 0
SVEFLAGS    ?= -march=armv8.2-a+sve -msve-vector-bits=512
B           := build
INC         := -I$(REBOUND_INC) -Isrc -Isve
KOBJ        := $(B)/py_ens_c.o $(B)/w512_c.o
ifeq ($(SVE),1)
KOBJ        += $(B)/py_ens_sve.o $(B)/w512_sve.o
endif

all: $(B)/planety_realq $(B)/planety_verdict $(B)/planety_trace1clone $(B)/planety_grid

$(B)/planety.o: src/planety.c src/planety.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(INC) -c $< -o $@

$(B)/py_ens_c.o: sve/py_ens.c sve/py_ens.h src/planety.h sve/w512.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(INC) -c $< -o $@

$(B)/w512_c.o: sve/w512.c sve/w512.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -ffp-contract=off $(INC) -c $< -o $@

$(B)/py_ens_sve.o: sve/py_ens.c sve/py_ens.h src/planety.h sve/w512.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(SVEFLAGS) -DW512_SVE $(INC) -c $< -o $@

$(B)/w512_sve.o: sve/w512.c sve/w512.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(SVEFLAGS) -DW512_SVE $(INC) -c $< -o $@

$(B)/planety_realq: src/planety_realq.c $(B)/planety.o $(KOBJ)
	$(CC) $(CFLAGS) $(if $(filter 1,$(SVE)),-DPY_USE_SVE,) $(INC) $< $(B)/planety.o $(KOBJ) $(LIBS) -o $@

$(B)/planety_verdict: src/planety_verdict.c $(B)/planety.o $(KOBJ)
	$(CC) $(CFLAGS) $(if $(filter 1,$(SVE)),-DPY_USE_SVE,) $(INC) $< $(B)/planety.o $(KOBJ) $(LIBS) -o $@

$(B)/planety_trace1clone: src/planety_trace1clone.c $(B)/planety.o $(KOBJ)
	$(CC) $(CFLAGS) $(INC) $< $(B)/planety.o $(KOBJ) $(LIBS) -o $@

$(B)/planety_grid: src/planety_grid.c $(B)/planety.o
	$(CC) $(CFLAGS) $(INC) $< $(B)/planety.o $(LIBS) -o $@

clean:
	rm -rf $(B)


TESTS := $(B)/test_twobody $(B)/test_grid $(B)/test_meanplane $(B)/test_giants $(B)/test_ens $(B)/test_realq $(B)/test_verdict

$(B)/test_%: tests/test_%.c $(B)/planety.o $(KOBJ) tests/check.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(INC) -Itests $< $(B)/planety.o $(KOBJ) $(LIBS) -o $@

test: $(TESTS)
	@for t in $(TESTS); do ./$$t || exit 1; done

.PHONY: all clean test
