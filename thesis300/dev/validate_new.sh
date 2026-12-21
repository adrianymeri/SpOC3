#!/usr/bin/env bash
cd /home/claude/pilot
for g in Z_nospike_s1 Z_nofill_s1 Z_linear_s1 Z_nopolish_s1 Z_w8_s1 T6_s1 T7_s1 T190_s1; do ./validate_all.sh "$g" "validate_final_$g"; done
echo ALLDONE > logs/validate_new.done
