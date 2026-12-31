#!/usr/bin/env bash
# Start both platforms from the distilled controller, before G1-specific feedback.
set -euo pipefail
if [[ $# != 3 || ( $1 != t2 && $1 != h2 ) ]]; then
    echo 'Usage: bash scripts/transfer.sh {t2|h2} OUTPUT_DIRECTORY G1_STUDENT' >&2
    exit 2
fi
robot=$1
adduction=.39
student=$(realpath "$3")
mkdir -p "$2"
cd "$2"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

train() {
    local course=$1 output=$2 input=$3
    shift 3
    if [[ $robot == h2 && $course == moguls ]]; then
        set -- "$@" --pole-length 1.173
    fi
    ski train "$robot" "$course" "$output" --input "$input" --envs 4096 "$@"
}

pick() {
    if [[ $robot == h2 && $1 == moguls ]]; then
        set -- "$@" --pole-length 1.173
    fi
    python -m skiing.training.select "$@"
}

combine() {
    python -m skiing.training.merge "$@"
}

if [[ $robot == t2 ]]; then
    train big-air transfer "$student" --steps 120 --sigma .072 --groups 256 \
        --elites 12 --retain .24 --strength .22 --seed 71001 --save-every 10
    ski calibrate launch transfer/start.pt launch.pt --envs 4096 --seed 71101
    pick big-air air.pt launch.pt transfer/model-{20..120..10}.pt \
        --trials 5 --position .6 --seed 72001
    train big-air grasp air.pt --options tuck 720 --cross-tuck --rotation \
        --steps 104 --groups 1024 --elites 15 --sigma .076 --strength .14 \
        --retain .38 --seed 71011 --save-every 8
    pick big-air grasp.pt air.pt grasp/model-{8..104..8}.pt --options tuck 720 \
        --trials 7 --position 1.2 --seed 72011
    train hockey-stop brake launch.pt --steps 96 --groups 1024 --elites 16 --sigma .088 \
        --strength .18 --retain .28 --seed 71003 --save-every 8
    pick hockey-stop brake.pt brake/model-96.pt brake/model-{8..88..8}.pt \
        --trials 8 --seed 72003
    train carving carving launch.pt --balance --steps 88 --groups 1024 --elites 16 \
        --sigma .071 --strength .21 --retain .24 --seed 71004 --save-every 8
    train slalom short launch.pt --plants --sustain --steps 80 --groups 512 --elites 16 \
        --sigma .052 --strength .36 --retain .19 --seed 71005 --save-every 8
    train moguls bumps launch.pt --balance --plants --weave --steps 96 --groups 512 \
        --elites 12 --sigma .073 --strength .18 --retain .25 --seed 71006 --save-every 8
    train downhill downhill launch.pt --balance --steps 80 --groups 512 --elites 14 \
        --sigma .061 --strength .33 --retain .22 --seed 71007 --save-every 8
else
    train big-air transfer "$student" --steps 120 --sigma .090 --groups 256 \
        --elites 12 --retain .24 --strength .17 --seed 81001 --save-every 10
    ski calibrate launch transfer/start.pt launch.pt --envs 4096 --seed 81101
    pick big-air air.pt launch.pt transfer/model-{20..120..10}.pt \
        --options straight tuck spread shifty --trials 5 --position .6 --seed 82001
    train big-air rotations launch.pt --options frontflip backflip 360 720 \
        --rotation --steps 104 --sigma .121 --groups 1024 --elites 14 \
        --strength .12 --retain .32 --seed 81002 --save-every 8
    # Refine the landings against the slope normal under the final hip limits.
    train big-air inversion rotations/model-104.pt --options frontflip backflip \
        --adduction-limit "$adduction" --steps 96 --groups 256 --elites 12 \
        --paired --sigma .031 --strength .37 --retain .28 --seed 81008 --save-every 8
    pick big-air spinning.pt rotations/model-104.pt rotations/model-{24..96..8}.pt \
        inversion/model-{64..96..8}.pt \
        --options frontflip backflip 360 720 --trials 5 --position .6 --seed 82002 \
        --test-adduction "$adduction"
    train big-air grasp air.pt --options tuck --steps 104 --groups 2048 \
        --elites 15 --sigma .11 --strength .14 --retain .38 --seed 81011 --save-every 8
    pick big-air grasp.pt air.pt grasp/model-{8..104..8}.pt --options tuck \
        --trials 7 --position 1.2 --seed 82011
    train hockey-stop pivot launch.pt --balance --steps 104 --groups 1024 --elites 16 --sigma .079 \
        --strength .12 --retain .29 --seed 81003 --save-every 8
    pick hockey-stop brake.pt pivot/model-104.pt pivot/model-{8..96..8}.pt \
        --trials 8 --seed 82003 --test-adduction "$adduction"
    train carving carving launch.pt --balance --steps 96 --groups 1024 --elites 12 \
        --sigma .087 --strength .14 --retain .27 --seed 81004 --save-every 8
    train slalom short launch.pt --balance --plants --steps 88 --groups 1024 --elites 14 \
        --sigma .079 --strength .17 --retain .23 --seed 81005 --save-every 8
    train moguls bumps launch.pt --balance --plants --weave --steps 104 --groups 512 \
        --elites 12 --sigma .087 --strength .15 --retain .24 --seed 81006 --save-every 8
    train downhill downhill launch.pt --balance --steps 88 --groups 512 --elites 14 \
        --sigma .086 --strength .19 --retain .22 --seed 81007 --save-every 8
fi

if [[ $robot == t2 ]]; then
    pick carving carving.pt carving/model-88.pt carving/model-{8..80..8}.pt \
        --trials 8 --seed 72004
    pick slalom short.pt short/model-80.pt short/model-{8..72..8}.pt \
        --trials 8 --seed 72005
    pick moguls bumps.pt bumps/model-96.pt bumps/model-{8..88..8}.pt \
        --trials 8 --seed 72006
    pick downhill downhill.pt downhill/model-80.pt downhill/model-{8..72..8}.pt \
        --trials 8 --seed 72007
    combine launch.pt jump-base.pt --take big-air grasp.pt --take hockey-stop brake.pt
    # Compare direct transfer with long arcs learned from T2's shorter turns.
    train carving arc short.pt --from-slalom --balance --technique --plants \
        --pressure --consistency --sustain --timing --angulation --steps 104 \
        --groups 512 --elites 12 --sigma .035 --strength .28 --retain .3 \
        --seed 71012 --save-every 8
    pick carving edges.pt carving.pt arc/model-{8..104..8}.pt \
        --trials 3 --play-trials 20 --seed 72012
    train moguls reach bumps.pt --technique --plants --weave --timing --arms \
        --steps 104 --groups 512 --elites 10 --sigma .164 --strength .17 --retain .33 \
        --seed 71013 --save-every 8
    pick moguls reach.pt bumps.pt reach/model-{8..104..8}.pt --trials 9 --seed 72013
    downhill_input=downhill.pt
    seed=71000
else
    pick carving carving.pt carving/model-96.pt carving/model-{8..88..8}.pt \
        --trials 8 --seed 82004
    pick slalom short.pt short/model-88.pt short/model-{8..80..8}.pt \
        --trials 8 --seed 82005 --test-adduction "$adduction"
    pick moguls bumps.pt bumps/model-104.pt bumps/model-{8..96..8}.pt \
        --trials 8 --seed 82006 --test-adduction "$adduction"
    pick downhill downhill.pt downhill/model-88.pt downhill/model-{8..80..8}.pt \
        --trials 8 --seed 82007 --test-adduction "$adduction"
    combine launch.pt jump-base.pt --take straight,tuck,spread,shifty grasp.pt \
        --take frontflip,backflip,360,720 spinning.pt --take hockey-stop brake.pt
    combine jump-base.pt safe.pt --take slalom short.pt --take moguls bumps.pt \
        --take carving carving.pt --adduction-limit "$adduction"
    combine launch.pt downhill-safe.pt --take downhill downhill.pt --adduction-limit "$adduction"
    train hockey-stop hold safe.pt --paired --refine --steps 88 --groups 128 \
        --elites 10 --strength .84 --sigma .021 --retain .29 --seed 81009 --save-every 8
    pick hockey-stop parked.pt safe.pt hold/model-{8..88..8}.pt --trials 10 --seed 82009 \
        --test-adduction "$adduction" --blend .6
    train slalom taps safe.pt --technique --timing --plants --sustain --arms \
        --steps 96 --groups 512 --elites 12 --sigma .123 --strength .19 --retain .32 \
        --seed 81018 --save-every 8
    pick slalom timed.pt safe.pt taps/model-{8..96..8}.pt --trials 9 --seed 82018
    train carving steep safe.pt --from-slalom --sustain --technique --steps 96 \
        --stop-after 40 --groups 1024 --elites 15 --sigma .024 --strength .165 \
        --retain .29 --seed 81021 --save-every 8
    train carving depth steep/model-40.pt --feedback --symmetric --technique \
        --pressure --consistency --sustain --steps 100 --groups 1024 --elites 9 \
        --sigma .037 --strength .15 --retain .38 --seed 81024 --save-every 8
    pick carving edges.pt steep/model-40.pt depth/model-{8..96..8}.pt depth/model-100.pt \
        --trials 9 --seed 82024
    train carving touch edges.pt --technique --plants --timing --pressure --consistency \
        --sustain --angulation --paired --refine --feedback --symmetric \
        --steps 88 --groups 512 --elites 10 --sigma .014 --strength .16 \
        --retain .34 --seed 81025 --save-every 8
    pick carving touch.pt edges.pt touch/model-{8..88..8}.pt --trials 9 --seed 82025
    train moguls reach safe.pt --technique --plants --weave --timing --arms \
        --steps 104 --stop-after 48 --groups 512 --elites 10 --sigma .164 \
        --strength .17 --retain .33 --seed 81013 --save-every 8
    # Check each line on snow before training the next adjustment. Pole
    # reaches can upset the balance of one side ahead of the other.
    pick moguls entry.pt safe.pt reach/model-{8..48..8}.pt --trials 10 --seed 82013
    train moguls grips entry.pt --options moguls-right --technique --plants \
        --weave --timing --arms --feedback --steps 84 --stop-after 64 --groups 1024 \
        --elites 10 --sigma .067 --strength .115 --retain .46 --seed 81027 --save-every 8
    train moguls trough entry.pt --options moguls-left --technique --timing \
        --plants --weave --sustain --stance --steps 88 --groups 512 --elites 10 \
        --sigma .012 --strength .205 --retain .38 --seed 81028 --save-every 8
    train moguls shoulder grips/model-64.pt --options moguls-right --technique --plants \
        --weave --timing --sustain --feedback --steps 96 --groups 512 --elites 10 \
        --sigma .016 --strength .18 --retain .34 --seed 81029 --save-every 8
    plants() {
        python -m skiing.training.plants "$@"
    }
    plants shoulder/model-96.pt reach-r --option moguls-right --phase reach \
        --pole-length 1.173 --sigma .014 --steps 78 --groups 32 --seed 82218
    plants trough/model-88.pt reach-l --option moguls-left --arm both --phase reach \
        --pole-length 1.173 --sigma .046 --steps 60 --groups 32 --seed 82219
    plants reach-r/best.pt timing-r --option moguls-right --phase timing --arm both \
        --pole-length 1.225 --sigma .017 --steps 92 --groups 24 --seed 82231
    plants reach-l/best.pt timing-l --option moguls-left --phase timing --arm both \
        --pole-length 1.225 --sigma .014 --steps 92 --groups 24 --seed 82232
    plants timing-r/best.pt fit-r --option moguls-right --phase finish \
        --pole-length 1.245 --sigma .010 --steps 114 --groups 24 --seed 82238
    plants timing-l/best.pt fit-l --option moguls-left --phase finish --arm both \
        --pole-length 1.245 --sigma .013 --steps 145 --groups 24 --seed 82239
    plants fit-r/best.pt full-r --option moguls-right --phase finish --arm both \
        --pole-length 1.25 --sigma .007 --steps 86 --groups 24 --seed 82241
    plants fit-l/best.pt full-l --option moguls-left --phase finish --arm both \
        --pole-length 1.25 --sigma .005 --steps 94 --groups 32 --seed 82240
    # Compare the progressive reach with fitting both arms at the final
    # length. A small change in reach can cause a pole to clip a ski.
    plants grips/model-16.pt direct-r --option moguls-right --arm both --phase reach \
        --pole-length 1.25 --sigma .046 --steps 80 --groups 32 --seed 82250 --strength .12
    plants direct-r/best.pt steady-r --option moguls-right --arm both --phase finish \
        --pole-length 1.25 --sigma .014 --steps 96 --groups 32 --seed 82251 --strength .12
    python -m skiing.training.select moguls reach.pt full-l/best.pt full-r/best.pt \
        steady-r/best.pt steady-r/model-96.pt trough/model-88.pt --trials 10 --seed 82255
    # Fit knee absorption on both lines with the final pole length. The two
    # mogul rows can be applied independently at the common policy export.
    ski train h2 moguls absorption --input reach.pt --envs 4096 --pole-length 1.25 \
        --paired --refine --stance --weave --technique --timing --plants --sustain \
        --elites 8 --groups 128 --steps 72 --stop-after 56 --strength .12 \
        --sigma .0035 --retain .39 --save-every 8 --seed 81031
    python -m skiing.training.select moguls absorption.pt reach.pt absorption/model-{8..56..8}.pt \
        --trials 10 --seed 82256 --workers 24
    downhill_input=downhill-safe.pt
    seed=81000
fi

train downhill outside "$downhill_input" --sustain --technique --angulation \
    --feedback --groups 512 --elites 9 --steps 96 --sigma .022 --retain .38 \
    --strength .26 --seed "$((seed+19))" --save-every 8
pick downhill outside.pt "$downhill_input" outside/model-{8..96..8}.pt \
    --trials 10 --seed "$((seed+1019))"

if [[ $robot == t2 ]]; then
    combine jump-base.pt ground.pt --take carving edges.pt --take downhill outside.pt \
        --take moguls reach.pt --take slalom short.pt
else
    train downhill race outside/model-96.pt --sustain --pressure --technique \
        --paired --refine --stance --groups 128 --elites 10 --steps 104 --stop-after 96 \
        --sigma .014 --strength .55 --retain .33 --seed 81030 --save-every 8
    pick downhill speedway.pt outside.pt race/model-{8..96..8}.pt --trials 10 --seed 82030
    combine safe.pt ground.pt --take carving touch.pt --take downhill speedway.pt \
        --take moguls reach.pt --take slalom timed.pt --take hockey-stop parked.pt
fi
