#!/usr/bin/env bash
# Learn both wall hits, distill them into the skier and train the oblique exit.
set -euo pipefail
robot=$1
root=$2
base="$root/$robot-base.pt"
g1="$root/pipe/g1"
mkdir -p "$root/pipe/$robot"
cd "$root/pipe/$robot"

teacher() {
    python -u -m skiing.training.halfpipe "$robot" "$@" --envs 4096
}

turns() {
    python -u -m skiing.training.pipe_turns "$base" "$expert" turns --envs 4096 \
        --begin 293 --groups 512 "$@"
    expert=turns/teacher.pt
}

rider() {
    python -u -m skiing.training.rider "$base" "$expert" "$1" --transition 293 \
        --steer "turns/$2.pt" --coupling "$3" --noise .025 "${@:4}"
}

release() {
    python -u -m skiing.training.steer student.pt release --envs 4096 --groups 256 \
        --halfpipe --release --across --paired --refine --clearance --elites 9 "$@"
}

speed() {
    python -u -m skiing.training.inertia "$1" speed.pt --envs 4096 --halfpipe \
        --speed "$2" --strength "$3" --seed "$4"
}

stop() {
    python -u -m skiing.training.optimize "$robot" hockey-stop "$1" --input "$2" \
        --envs 4096 --linked --halfpipe --refine --paired --save-every 8 "${@:3}"
}

tricks() {
    python -u -m skiing.training.wall_tricks "$1" "$expert" options.pt --workers 10 "${@:2}"
}

calibrate() {
    python -u -m skiing.training.attitude options.pt bias.pt --envs 4096 \
        --strength "$1" --seed "$2"
}

choice() {
    python -u -m skiing.training.wall_choice "$1" automatic.pt --envs 4096 \
        --strength "$2" --seed "$3"
}

extra=()
case "$robot" in
    g1)
        teacher approach approach --steps 110 --stop-after 88 --last 17 --seed 413001 \
            --init 52 --end 142 --sigma .263 --retain .47
        teacher spread spread --input approach/best-88.pt --first 49 --last 143 --init 108 \
            --end 150 --tip .83 --power 2.2 --seed 413012 --steps 94 --stop-after 80 --sigma .102
        teacher shifty shifty --input spread/best-80.pt --follow approach/best-88.pt \
            --first 139 --last 291 --init 206 --end 295 --tip 1.02 --power .14 \
            --seed 413033 --steps 142 --sigma .197 --gain 1.2 --elites 9
        expert=shifty/model-142.pt
        turns --seed 413081 --steps 112 --stop-after 64 --sigma .143 --noise .012 \
            --init 92 --end 256 --goal 11.42 --alternates shifty/best-142.pt \
            shifty/{model,best}-{136,128,120}.pt
        rider student.pt model-64 .001
        release --sigma .073 --strength .02 --exit-speed 10.1 --seed 414130 \
            --steps 64 --stop-after 16
        speed release/mean-16.pt 10 .035 414104
        tricks speed.pt
        calibrate .01 414501
        choice bias.pt .035 414401
        # Train on the eight actual exits, including both walls and every
        # trick pair. The wall skis engage differently on the flat.
        stop feedback automatic.pt --feedback --seed 414208 --strength .004 --sigma .014 \
            --steps 104 --groups 256 --elites 10 --floor .1 --retain .40 --regularization .05
        python -m skiing.training.select halfpipe pivot.pt feedback/model-{80,88,96,104}.pt \
            --trials 0 --play-trials 12 --seed 414601 \
            --speeds 9.6 9.7 9.8 9.825 9.85 9.875 9.9 9.925 9.95 10 10.1
        # Increase entry speed once the oblique pivot is stable. Estimate it
        # from the actual wall exits before shortening the glide.
        python -u -m skiing.training.inertia pivot.pt early.pt --envs 4096 --halfpipe \
            --speed 11.04 --strength .008 --seed 414107
        stop stance early.pt --stance --seed 414209 --strength .003 --sigma .009 \
            --steps 104 --groups 128 --elites 8 --floor .10 --retain .35 --regularization .05
        python -m skiing.training.select halfpipe result.pt early.pt stance/model-{40..104..8}.pt \
            --trials 0 --play-trials 12 --seed 414602 --workers 24 --speed-offsets -.1 -.05 0 .05 .1
        final=result.pt
        ;;
    t2)
        teacher spread spread --input "$g1/spread/best-40.pt" --last 145 --init 54 \
            --end 150 --power 1.55 --seed 413021 --steps 128 --stop-after 88 --sigma .128
        teacher shifty shifty --input spread/model-88.pt --follow "$g1/approach/best-88.pt" \
            --first 130 --last 291 --init 188 --end 295 --tip .91 --gain 1.25 --power .14 \
            --seed 413034 --steps 142 --stop-after 64 --sigma .167
        teacher shifty landing --input shifty/model-64.pt --exit 56 --first 205 --last 292 \
            --init 247 --end 295 --power .41 --steps 100 --stop-after 80 --sigma .144 \
            --elites 9 --seed 413036
        teacher shifty balance --input landing/model-80.pt --exit 56 --first 160 --last 292 \
            --init 235 --end 296 --power .47 --steps 124 --sigma .088 --elites 9 \
            --native-pair --noise .010 --groups 512 --retain .32 --seed 413042
        expert=balance/model-124.pt
        turns --input "$g1/turns/model-56.pt" --seed 413084 --steps 100 --stop-after 72 \
            --sigma .104 --noise .013 --init 92 --end 249 --goal 11.35 \
            --alternates balance/best-124.pt balance/{model,best}-{120,112,104,96}.pt
        python -u -m skiing.training.pipe_turns "$base" "$expert" wide --envs 4096 \
            --begin 293 --groups 512 --seed 413086 --steps 104 --stop-after 40 \
            --sigma .079 --noise .0025 --init 191 --end 271 --goal 11.45 \
            --input turns/model-64.pt --wide-stance
        candidates=(wide/{model,best}-{8,16,24,32,40}.pt)
        rider student.pt model-48 .008 --alternates "${candidates[@]}"
        release --sigma .08 --strength .011 --exit-speed 9.93 --seed 414131 \
            --steps 60 --stop-after 8
        # Keep the rider that produced the release training states.
        speed release/mean-8.pt 9.86 .013 414102
        stop stance speed.pt --stance --seed 414202 --strength .013 --sigma .009 \
            --steps 86 --groups 128 --elites 8 --floor .10 --retain .33 \
            --regularization .075 --stop-after 72
        python -u -m skiing.training.steer release/mean-8.pt edge --envs 4096 --groups 256 \
            --halfpipe --release --across --paired --refine --clearance --elites 9 \
            --sigma .081 --strength .01 --exit-speed 9.88 --seed 414137 \
            --steps 68 --retain .44 --stop-after 24
        tricks stance/model-72.pt --paired both
        calibrate .003 414502
        choice bias.pt .004 414402
        python -m skiing.training.merge automatic.pt exit.pt \
            --take wall-release edge/mean-24.pt
        # Learn the pivot on all eight approaches after fitting the gestures.
        stop pivot exit.pt --feedback --clearance --joint-margin --snow-margin .006 \
            --hold --seed 414213 --strength .0015 --sigma .012 --steps 96 \
            --groups 128 --elites 8 --floor .1 --retain .40 --regularization .05
        python -m skiing.training.select halfpipe result.pt exit.pt pivot/model-{24..96..8}.pt \
            --trials 0 --play-trials 10 --seed 414604 --workers 24 \
            --speed-offsets -.10 -.05 0 .05 .10
        final=result.pt
        ;;
    h2)
        teacher spread spread --input "$g1/spread/best-40.pt" --last 145 --init 54 \
            --end 150 --power 1.4 --seed 413022 --steps 128 --stop-after 96 --sigma .152
        teacher shifty shifty --input spread/model-96.pt --follow "$g1/approach/best-88.pt" \
            --first 128 --last 291 --init 188 --end 295 --tip .91 --gain 1.25 --power .14 \
            --seed 413035 --steps 142 --stop-after 120 --sigma .163
        teacher shifty balance --input shifty/model-120.pt --exit 56 --first 156 --last 292 \
            --init 231 --end 296 --power .47 --steps 126 --stop-after 112 --sigma .072 \
            --elites 9 --noise .009 --groups 512 --retain .31 --seed 413041
        expert=balance/model-112.pt
        turns --input "$g1/turns/model-56.pt" --seed 413087 --steps 104 --stop-after 80 \
            --sigma .106 --noise .003 --init 132 --end 316 --goal 10.7 \
            --alternates balance/best-112.pt balance/{model,best}-{104,96,88}.pt
        rider student.pt model-64 .003 --alternates turns/best-64.pt \
            turns/{model,best}-{48,56,72,80}.pt
        release --sigma .105 --strength .002 --exit-speed 9.15 --seed 414132 \
            --steps 60 --stop-after 16
        speed release/mean-16.pt 10.4 .004 414103
        stop feedback speed.pt --feedback --seed 414201 --strength .003 --sigma .022 \
            --steps 128 --groups 256 --elites 10 --floor .1 --retain .45 \
            --regularization .05 --stop-after 56
        tricks feedback/model-56.pt --paired crossing
        calibrate .003 414503
        # Train on the rider's own exits. Check both skis for renewed drift
        # through the last two seconds, several seconds after the pivot.
        python -m skiing.training.select wall-release aligned.pt bias.pt --workers 24
        stop brake aligned.pt --tracking --joint-margin --clearance --snow-margin .006 \
            --hold full --steps 96 --stop-after 64 --groups 128 --elites 8 --sigma .006 \
            --floor .10 --strength .0015 --retain .34 --seed 414217 --regularization .06
        python -m skiing.training.select halfpipe pivot.pt aligned.pt brake/model-{8..64..8}.pt \
            --trials 0 --play-trials 12 --seed 414605 --workers 24
        stop balance-stop pivot.pt --stance --joint-margin --clearance --snow-margin .006 \
            --rate-margin .085 --hold full --steps 80 --stop-after 64 --groups 128 \
            --elites 8 --sigma .005 --floor .12 --strength .001 --retain .36 \
            --seed 414220 --regularization .06 --average-from 32
        python -m skiing.training.select halfpipe exit.pt pivot.pt balance-stop/model-{32..64..8}.pt \
            --trials 0 --play-trials 12 --seed 414607 --workers 24 \
            --speed-offsets .01 .02 .03
        choice exit.pt .008 414403
        python -u -m skiing.training.wall_tricks automatic.pt "$expert" refined.pt \
            --paired crossing --refit-landings --workers 10
        python -m skiing.training.select halfpipe result.pt automatic.pt refined.pt \
            --trials 0 --play-trials 16 --seed 414606 --workers 16
        final=result.pt
        extra=(--take moguls "$root/h2/absorption.pt")
        ;;
    *) echo "Unknown robot $robot" >&2; exit 2 ;;
esac
python -m skiing.training.merge "$base" "$root/$robot.pt" --take halfpipe "$final" "${extra[@]}"
