#!/usr/bin/env bash
# Run from the activated project environment. All inputs are made under RUN_DIR.
set -euo pipefail
if [[ $# == 0 || $1 == --help ]]; then
    echo 'Usage: bash scripts/train.sh RUN_DIR [perception experts moguls collect fit refine g1 t2 h2 verify]'
    exit 0
fi
scripts=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
shift
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
# Native selection runs many independent simulations in worker processes.
export OPENBLAS_NUM_THREADS=1

expert() {
    python -u -m skiing.training.expert g1 "$@" --envs 4096
}

reach() {
    python -u -m skiing.training.reach "$@"
}

perception() {
    python -u -m skiing.training.perceive g1 vision.pt --envs 4096
}

experts() {
    expert big-air flips --names frontflip backflip --steps 120 --groups 2048 \
        --elites 16 --sigma .47 --symmetric --seed 61102
    expert big-air landings --names frontflip backflip --input flips/mean-120.pt \
        --phase shape --steps 104 --groups 128 --elites 11 --sigma .041 \
        --symmetric --seed 61210 --retain .29 --paired --noise .46 --stop-after 86
    expert big-air spins --names 360 720 --steps 144 --groups 2048 \
        --elites 12 --sigma .36 --retain .38 --seed 61103
    expert big-air rotation --names 360 720 --input spins/mean-144.pt --phase shape \
        --steps 90 --groups 128 --elites 11 --sigma .036 --seed 61205 \
        --retain .25 --paired --noise .43
    expert big-air poses --names straight tuck spread shifty --steps 96 \
        --groups 1024 --elites 18 --sigma .21 --retain .27 --seed 61108
    expert big-air air --names straight tuck spread shifty --input poses/mean-96.pt \
        --phase shape --steps 92 --groups 64 --elites 8 --sigma .032 \
        --seed 61302 --retain .25 --paired --noise .52 --stop-after 56
    expert hockey-stop brake --steps 128 --groups 4096 --elites 28 \
        --sigma .26 --retain .21 --seed 61104 --stop-after 41
    expert hockey-stop park --input brake/mean-41.pt --phase hold --steps 92 \
        --groups 256 --elites 12 --sigma .031 --paired --mirror --noise .55 \
        --retain .32 --seed 61303 --stop-after 41

    expert downhill glide --steps 74 --groups 2048 --elites 16 \
        --sigma .21 --symmetric --knees --seed 61109 --retain .28 --stop-after 36
    expert downhill downhill --input glide/mean-36.pt --phase refine --steps 62 \
        --groups 512 --elites 14 --sigma .109 --symmetric --knees --seed 61207 \
        --retain .28 --paired --mirror --noise .42

    expert carving edge --steps 82 --groups 2048 --elites 17 \
        --sigma .218 --symmetric --knees --seed 61106 --retain .32 --stop-after 76
    expert carving pressure --input edge/mean-76.pt --phase shape --steps 68 \
        --groups 256 --elites 14 --sigma .028 --symmetric --knees --seed 61201 \
        --retain .18 --paired --mirror --noise .34 --stop-after 46
    reach carving pressure/best-46.pt carve-reach.pt --blend .77 --spread .07
    expert carving carving --input carve-reach.pt --phase refine --steps 84 \
        --groups 512 --elites 11 --sigma .029 --symmetric --seed 61206 \
        --retain .32 --paired --mirror --noise .17

    expert slalom short --steps 90 --groups 2048 --elites 23 --sigma .21 \
        --symmetric --knees --seed 61105 --retain .27 --stop-after 66
    expert slalom turns --input short/mean-66.pt --phase shape --steps 60 \
        --groups 256 --elites 14 --sigma .033 --symmetric --knees --seed 61202 \
        --retain .21 --paired --mirror --noise .38 --stop-after 31
    reach slalom turns/mean-31.pt slalom-reach.pt --blend 1.01 --spread .14
    expert slalom slalom --input slalom-reach.pt --phase refine --steps 68 \
        --groups 512 --elites 16 --sigma .032 --symmetric --seed 61204 \
        --retain .24 --paired --mirror --noise .26
}

moguls() {
    expert moguls bumps --steps 100 --groups 4096 --elites 14 --sigma .17 \
        --symmetric --knees --seed 61107 --retain .37 --stop-after 91
    expert moguls absorb --input bumps/mean-91.pt --phase shape --steps 104 \
        --groups 512 --elites 12 --sigma .076 --symmetric --knees --seed 61203 \
        --retain .28 --paired --noise .19 --stop-after 36
    reach moguls absorb/mean-36.pt mogul-reach.pt --blend .81 --spread .175
    expert moguls moguls --input mogul-reach.pt --phase refine --steps 86 \
        --groups 512 --elites 12 --sigma .033 --symmetric --seed 61301 \
        --retain .26 --paired --noise .17 --stop-after 66
    expert moguls bumps-right --steps 91 --groups 4096 --elites 14 --sigma .18 \
        --symmetric --knees --seed 61208 --retain .32 --right --stop-after 51
    expert moguls absorb-right --input bumps-right/mean-51.pt --phase shape \
        --steps 92 --groups 512 --elites 12 --sigma .068 --symmetric --knees \
        --seed 61300 --retain .27 --paired --noise .19 --right --stop-after 41
    reach moguls absorb-right/mean-41.pt right-reach.pt --blend .89 --spread .21 --right
    expert moguls moguls-right --input right-reach.pt --right --phase refine \
        --steps 91 --groups 512 --elites 13 --sigma .034 --symmetric \
        --seed 61304 --retain .26 --paired --noise .16 --stop-after 21
}

record() {
    local seed=$1 noise=$2 keep=$3
    shift 3
    python -u -m skiing.training.distill collect vision.pt data --envs 4096 \
        --seed "$seed" --strength "$noise" --keep "$keep" \
        --expert downhill downhill/mean-62.pt \
        --expert carving carving/mean-84.pt \
        --expert slalom slalom/mean-68.pt \
        --expert moguls-left moguls/mean-66.pt \
        --expert moguls-right moguls-right/mean-21.pt \
        --expert straight,tuck,spread,shifty air/mean-56.pt \
        --expert 360,720 rotation/mean-90.pt \
        --expert frontflip,backflip landings/mean-86.pt \
        --expert hockey-stop park/best-41.pt "$@"
}

collect() {
    record 62001 .023 96 --courses downhill carving slalom
    record 62002 .27 160 --courses downhill carving slalom
    record 62003 .65 160 --courses downhill carving slalom
    record 62004 1 128 --courses downhill carving slalom
    record 62005 2 96 --courses downhill carving slalom
    record 62101 .02 576 --courses big-air
    record 62102 .34 768 --courses big-air
    record 62103 .67 768 --courses big-air --position .54
    record 62104 1 768 --courses big-air --position 1.2
    record 62105 2 512 --courses big-air --position 2.4
    record 62106 .12 512 --courses big-air --position 2.4
    record 62201 .018 128 --courses moguls
    record 62202 .21 160 --courses moguls
    record 62203 .43 160 --courses moguls
    record 62204 1 128 --courses moguls
    record 62205 2 96 --courses moguls
    record 62301 .02 128 --courses hockey-stop --stop-tick 20
    record 62302 .17 96 --courses hockey-stop --stop-tick 10
    record 62303 .37 128 --courses hockey-stop --stop-tick 26
    record 62304 .60 128 --courses hockey-stop --stop-tick 15
    record 62305 1 128 --courses hockey-stop --stop-tick 20
    record 62306 2 96 --courses hockey-stop --stop-tick 23
    record 62307 .23 96 --courses hockey-stop --stop-tick 30
    record 62308 .8 96 --courses hockey-stop --stop-tick 12
}

fit() {
    python -u -m skiing.training.distill fit vision.pt data motor --steps 32000 \
        --batch 48 --noise .019 --lr .0018 --seed 62401
    # Label histories visited by mixtures of the first student and its instructors.
    local -a mix=(--student motor/model-32000.pt --blend 1)
    local -a turns=(--courses downhill carving slalom moguls)
    record 62501 .028 80 "${mix[@]}" "${turns[@]}"
    record 62502 .19 112 "${mix[@]}" "${turns[@]}"
    record 62503 .45 112 "${mix[@]}" "${turns[@]}"
    record 62504 1 96 "${mix[@]}" "${turns[@]}"
    record 62505 2 80 "${mix[@]}" "${turns[@]}"
    record 62601 .045 352 "${mix[@]}" --courses big-air
    record 62602 .44 384 "${mix[@]}" --courses big-air --position .6
    record 62603 1 384 "${mix[@]}" --courses big-air --position 2.4
    record 62604 2 272 "${mix[@]}" --courses big-air --position 1.2
    record 62605 .22 320 "${mix[@]}" --courses big-air --position 2.4
    record 62701 .15 88 "${mix[@]}" --courses hockey-stop --stop-tick 5
    record 62702 .23 104 "${mix[@]}" --courses hockey-stop --stop-tick 35
    record 62703 .48 96 "${mix[@]}" --courses hockey-stop --stop-tick 14
    record 62704 .6 96 "${mix[@]}" --courses hockey-stop --stop-tick 29
    record 62705 1 112 "${mix[@]}" --courses hockey-stop --stop-tick 19
    record 62706 2 88 "${mix[@]}" --courses hockey-stop --stop-tick 22
    python -u -m skiing.training.distill fit vision.pt data student \
        --resume motor/model-32000.pt --steps 16000 --batch 48 --noise .008 \
        --lr .00048 --seed 62801
    python -m skiing.training.select student student.pt \
        student/model-{12000,14000,16000}.pt --trials 0
}

refine() {
    ski train g1 hockey-stop stop --envs 4096 --input student.pt \
        --steps 84 --groups 128 --elites 10 --paired --strength .8 --sigma .019 \
        --retain .29 --save-every 7 --seed 63001
    python -m skiing.training.select hockey-stop brake.pt student.pt \
        stop/model-{7..84..7}.pt --seed 64012 --trials 10
    ski train g1 carving carving-tracking --envs 4096 --input student.pt \
        --pressure --consistency --sustain --technique --timing --plants \
        --paired --refine --groups 128 --elites 9 --steps 80 --tracking \
        --sigma .0052 --retain .3 --seed 63002 --save-every 8 --strength .82
    python -m skiing.training.select carving edges.pt student.pt \
        carving-tracking/model-{8..80..8}.pt --trials 8 --seed 64013
    ski train g1 big-air flight --envs 4096 --input student.pt \
        --steps 104 --groups 32 --elites 5 --sigma .021 --adaptive --paired \
        --refine --position 1.5 --strength 1 --save-every 8 --retain .25 --seed 63003
    python -m skiing.training.select big-air adaptive.pt student.pt \
        flight/model-{8..104..8}.pt --trials 6 --seed 64014
    python -m skiing.training.select big-air approach.pt adaptive.pt student.pt \
        flight/model-{8..104..8}.pt --options straight tuck shifty spread backflip \
        --trials 5 --position 2.6 --seed 64015
    ski train g1 moguls weave --envs 4096 --input student.pt \
        --steps 88 --groups 128 --elites 10 --paired --refine --tracking \
        --technique --timing --plants --weave --strength .85 --sigma .0055 \
        --retain .27 --save-every 8 --seed 63004
    python -m skiing.training.select moguls weave.pt student.pt \
        weave/model-{8..88..8}.pt --trials 10 --seed 64016
    ski train g1 downhill arcs --envs 4096 --input student.pt \
        --steps 80 --groups 128 --elites 10 --paired --refine --tracking \
        --sustain --technique --strength 1 --sigma .007 --retain .27 \
        --save-every 8 --seed 63005
    python -m skiing.training.select downhill arcs.pt student.pt \
        arcs/model-{8..80..8}.pt --trials 10 --seed 64017
    ski train g1 carving grip --envs 4096 --input edges.pt \
        --pressure --consistency --sustain --technique --timing --plants \
        --paired --refine --groups 128 --elites 9 --steps 96 --adaptive \
        --sigma .007 --retain .26 --seed 63006 --save-every 8 --strength 1
    python -m skiing.training.select carving grip.pt edges.pt \
        grip/model-{8..96..8}.pt --trials 10 --seed 64018
    ski train g1 big-air rotations --envs 4096 --input approach.pt \
        --options frontflip backflip 360 720 --tracking --paired --refine \
        --steps 88 --groups 64 --elites 8 --sigma .0047 --position 1.2 \
        --strength 1 --retain .24 --save-every 8 --seed 63007
    python -m skiing.training.select big-air rotations.pt approach.pt \
        rotations/model-{8..88..8}.pt --options frontflip backflip 360 720 \
        --trials 10 --position 1.6 --seed 64019
    ski train g1 big-air balance --envs 4096 --input approach.pt \
        --options straight tuck spread shifty --feedback --paired --refine \
        --steps 96 --groups 64 --elites 8 --sigma .008 --position 2.8 \
        --strength 1 --retain .21 --save-every 8 --seed 63008
    python -m skiing.training.select big-air poses.pt approach.pt \
        balance/model-{8..96..8}.pt --options straight tuck spread shifty \
        --trials 8 --position 2.8 --seed 64020
    ski train g1 moguls bumps-stance --envs 4096 --input weave.pt \
        --options moguls-right --steps 96 --groups 256 --elites 11 --paired \
        --refine --stance --technique --timing --plants --weave --sustain \
        --strength .85 --sigma .0075 --retain .26 --save-every 8 --seed 63009
    python -m skiing.training.select moguls bumps.pt weave.pt \
        bumps-stance/model-{8..96..8}.pt --trials 10 --seed 64021
    ski train g1 downhill outside --envs 4096 --input arcs.pt --steps 80 \
        --groups 128 --elites 10 --paired --refine --feedback --angulation \
        --sustain --technique --strength .86 --sigma .013 --retain .29 \
        --save-every 8 --seed 63010
    python -m skiing.training.select downhill outside.pt arcs.pt \
        outside/model-{8..80..8}.pt --trials 10 --seed 64022
    ski train g1 carving edges-stance --envs 4096 --input grip.pt --pressure \
        --consistency --sustain --technique --timing --plants --paired --refine \
        --groups 128 --elites 10 --steps 96 --stance --sigma .0064 --retain .27 \
        --seed 63011 --save-every 8 --strength 1
    python -m skiing.training.select carving stance.pt grip.pt \
        edges-stance/model-{8..96..8}.pt --trials 10 --seed 64023
    ski train g1 big-air air-stance --envs 4096 --input rotations.pt \
        --options frontflip 720 --steps 104 --groups 128 --elites 9 --paired \
        --refine --stance --sigma .009 --position .5 --strength 1 --retain .25 \
        --seed 63012 --save-every 8
    python -m skiing.training.select big-air spin.pt rotations.pt \
        air-stance/model-{8..104..8}.pt --options frontflip 720 \
        --trials 15 --position 1.2 --seed 64024
    ski train g1 big-air tuck --envs 4096 --input balance/model-96.pt \
        --options tuck --arms --paired --refine --steps 64 --groups 256 \
        --elites 10 --sigma .018 --position 2.8 --strength .84 --retain .23 \
        --seed 63013 --save-every 8
    python -m skiing.training.select big-air tuck.pt poses.pt \
        tuck/model-{8..64..8}.pt --options tuck --trials 10 --position 2.4 --seed 64025
    python -m skiing.training.merge student.pt combined.pt \
        --take downhill outside.pt --take carving stance.pt --take moguls bumps.pt \
        --take hockey-stop brake.pt --take straight,tuck,spread,shifty tuck.pt \
        --take frontflip,backflip,360,720 spin.pt
}

finish_platform() {
    local robot=$1
    local root=$PWD
    if [[ $robot == g1 ]]; then
        bash "$scripts/runout.sh" g1 "$root"
        ski calibrate choice settled.pt g1-base.pt --envs 4096 --batches 34 --preference .85
        bash "$scripts/halfpipe.sh" g1 "$root"
        return
    fi
    bash "$scripts/transfer.sh" "$robot" "$root/$robot" "$root/student.pt"
    (
        cd "$robot"
        bash "$scripts/runout.sh" "$robot" "$root"
        ski calibrate choice combined.pt "$root/$robot-base.pt" --envs 4096 \
            --batches 34 --preference .85
    )
    bash "$scripts/halfpipe.sh" "$robot" "$root"
}

verify() {
    local robot status=0
    for robot in g1 t2 h2; do
        ski verify "$robot" --input "$robot.pt" --ablate --output "$robot.json" || status=1
    done
    return "$status"
}

if [[ $# == 0 ]]; then
    set -- perception experts moguls collect fit refine g1 t2 h2 verify
fi
for stage in "$@"; do
    case "$stage" in
        perception|experts|moguls|collect|fit|refine|verify) "$stage" ;;
        g1|t2|h2) finish_platform "$stage" ;;
        *) echo "Unknown training stage $stage" >&2; exit 2 ;;
    esac
done
