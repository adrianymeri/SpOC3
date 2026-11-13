# Build the shared engine. -march=native uses the build machine's vector
# units (AVX-512 on the Xeon Gold 6130 server); build it on the machine
# that runs the campaign (campaign/install.sh does).
CC ?= cc
CFLAGS ?= -O3 -march=native -fPIC -Wall -Wextra -Wno-unused-parameter
libtorso.so: torso_engine.c
	$(CC) $(CFLAGS) -shared -o $@ $< -lm
clean:
	rm -f libtorso.so libgbs.so

# The GBS method's event-driven decoder. It includes torso_engine.c unchanged
# and adds one decoder; libtorso.so above is not affected. -ffp-contract=off:
# no fused multiply-add, so the potentials are the same on every machine and
# can be reproduced bit for bit by the numpy reference in tests/.
libgbs.so: gbs_engine.c torso_engine.c
	$(CC) $(CFLAGS) -ffp-contract=off -shared -Wl,-Bsymbolic -o $@ gbs_engine.c -lm
