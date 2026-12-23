#!/bin/bash
# ab.sh <seconds> <outroot> <seed> <instance>:<tag> ...
PY=/tmp/claude-0/s/542816192557/scratchpad/py310/bin/python
s=$1; o=$2; sd=$3; shift 3
cd /home/claude/spoc3_clone
L='mask=["static","twin share alive","clique quota deficit"]'
for x in "$@"; do
  i=${x%%:*}; t=${x##*:}; d=$o/$i/$t.s$sd; [ -f $d/done ] && continue; mkdir -p $d
  P=(); m=gbs
  case $t in
    base) ;;
    star) P=(--param star=true);;
    local) P=(--param "$L");;
    starlocal) P=(--param star=true --param "$L");;
    starrest) P=(--param star=true --param restart=true);;
    slr2) P=(--param star=true --param restart=true --param "$L");;
    slr3) P=(--param star=true --param restart=true --param 'start="network"' --param "$L");;
    pure) P=(--param star=true --param restart=true --param 'start="network"' --param "$L" --param polish=false);;
    local2) P=(--param "$L");;
    starlocalrest) P=(--param star=true --param restart=true --param "$L");;
    rgx) m=rgx;;
    rgxstar) m=rgx; P=(--param star=true);;
    starnoplastic) P=(--param star=true --param plastic=false);;
    starlinear) P=(--param star=true --param plastic=false --param grow=false --param polish=false);;
    starlocallinear) P=(--param star=true --param plastic=false --param grow=false --param polish=false --param "$L");;
  esac
  f=data/$i.gr; [ -f $f ] || f=/tmp/claude-0/s/542816192557/scratchpad/pilot/$i.gr; [ -f $f ] || f=/tmp/claude-0/s/542816192557/scratchpad/pace_small/$i.gr
  $PY campaign/run_method.py --method $m --instance $f --run-dir $d --until-budget $s --seed $sd --quiet "${P[@]}" 2>&1 | tail -1 | sed "s/$/  [$t]/" && touch $d/done
done
