#!/usr/bin/env bash
cd /home/claude/pilot
./validate_all.sh "Z600_s1" validate_final_z600
./validate_all.sh "Z_base_s2" validate_final_s2
./validate_all.sh "Z_trees_s1" validate_final_trees
./validate_all.sh "Z_noextract_s1" validate_final_noextract
./validate_all.sh "Z_noplastic_s1" validate_final_noplastic
./validate_all.sh "Z_nogrow_s1" validate_final_nogrow
echo ALLDONE > logs/validate_rest.done
