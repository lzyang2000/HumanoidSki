#!/usr/bin/env bash
# Run in the current robot's training directory, after landing and braking have
# converged. G1's turn gains provide an initial point for T2 and H2.
set -euo pipefail
robot=$1
g1=$2

landing() {
    python -u -m skiing.training.runout "$@" --envs 4096
}

steer() {
    python -u -m skiing.training.steer "$@" --envs 4096
}

ramp() {
    local input=$1
    shift
    ski train "$robot" hockey-stop ramp --input "$input" --envs 4096 "$@"
}

finish() {
    local exit_model=$1 stop_model=$2 speed=$3 noise=$4 seed=$5
    python -m skiing.training.merge "$exit_model" approach-flat.pt \
        --take runout-stop "$stop_model"
    python -u -m skiing.training.glide approach-flat.pt glide-flat --envs 4096 \
        --steps 48 --groups 256 --speed "$speed" --strength "$noise" --seed "$((94830+seed))"
    python -u -m skiing.training.inertia glide-flat/model.pt speed.pt --envs 4096 \
        --speed "$speed" --strength .6 --seed "$((94850+seed))"
    # Give each pivot proposal 32 entries spanning the eight landings.
    ski train "$robot" hockey-stop finish --input speed.pt --envs 4096 \
        --linked --paired --refine --feedback --steps 96 --groups 128 --elites 8 \
        --sigma .012 --floor .09 --strength .04 --retain .41 --seed "$((94870+seed))" \
        --regularization .04 --save-every 8
}

settle() {
    local input=$1 seed=$2
    shift 2
    ski train "$robot" hockey-stop settle --input "$input" --envs 4096 \
        --linked --paired --refine --stance --hold --joint-margin --steps 64 \
        --groups 128 --elites 8 --sigma .005 --floor .11 --strength .018 \
        --retain .34 --seed "$seed" --regularization .08 --save-every 8 "$@"
}

paired_pivot() {
    local seed=$1 strength=$2
    shift 2
    # Evaluate both directions from identical landings. Fit tracking on
    # the loaded skis, then compare complete runs in native MuJoCo.
    ski train "$robot" hockey-stop pivot-paired --input runout.pt --envs 4096 \
        --linked --paired --both-sides --refine --tracking --hold --clearance \
        --joint-margin --steps 112 --groups 128 --elites 8 --sigma .009 --floor .10 \
        --strength "$strength" --retain .38 --seed "$seed" --regularization .05 --save-every 8
    python -m skiing.training.select runout settled.pt runout.pt pivot-paired/model-{48..112..8}.pt \
        --trials 0 --play-trials 6 --seed "$((seed+500))" --workers 24 \
        --speed-offsets -.06 -.04 -.02 0 .02 .04 .06
    ski train "$robot" hockey-stop support --input settled.pt --envs 4096 \
        --linked --paired --both-sides --refine --stance --hold --clearance \
        --joint-margin --snow-margin .006 --steps 80 --groups 128 --elites 8 \
        --sigma .004 --floor .10 --strength .008 --retain .30 \
        --seed "$((seed+100))" --regularization .08 --save-every 8
    python -m skiing.training.select runout linked-stop.pt settled.pt support/model-{8..80..8}.pt \
        --trials 0 --play-trials 6 --seed "$((seed+600))" --workers 24 \
        --speed-offsets -.04 -.02 0 .02 .04 "$@"
}

case "$robot" in
    g1)
        landing combined.pt recovery --distance 19.6 --steps 88 --stop-after 24 \
            --sigma .19 --groups 512 --seed 90116
        steer recovery/best-24.pt turns --steps 128 --stop-after 88 \
            --groups 1024 --elites 14 --sigma .137 --seed 93320 --retain .28
        steer recovery/best-24.pt curve --wide --ski-heading --start-from turns/model-88.pt \
            --steps 132 --stop-after 80 --groups 512 --elites 10 --sigma .091 \
            --seed 93530 --retain .35 --strength .31
        landing recovery/best-24.pt balance-flat --paired --strength .43 --groups 64 \
            --elites 7 --sigma .137 --retain .28 --steps 88 --stop-after 32 --seed 90516
        # Grow the horizon through the second edge change before handing
        # the skier to the next pair of turns.
        steer balance-flat/model-32.pt first --start-from curve/model-80.pt \
            --onset 15.6 --exit-speed 10.45 --wide --ski-heading --clearance --paired \
            --steps 112 --groups 256 --elites 9 --sigma .091 \
            --seed 94731 --retain .39 --strength .29
        # Check both edge changes for every trick before extending the turns.
        python -m skiing.training.handoff first/mean-112.pt start.pt \
            --alternates first/model-112.pt first/{model,mean}-{104,96,88,80,72,64}.pt \
            --recoveries balance-flat/{best,model}-{8,16,24,32}.pt \
            --blend .25 .5 1 --exit-speed 15.3 --trials 2 --workers 24 --seed 94800
        steer start.pt linked --extend --clearance --paired --ski-heading \
            --steps 90 --groups 256 --elites 10 --sigma .085 \
            --seed 94811 --retain .35 --strength .32 --exit-speed 11.12
        python -m skiing.training.handoff linked/mean-90.pt turns.pt --turn 4 \
            --alternates linked/model-90.pt linked/{model,mean}-{88,80,72,64,56,48,40,32}.pt \
            --recoveries balance-flat/{best,model}-{8,16,24,32}.pt \
            --blend .25 .5 1 --exit-speed 11.15 --trials 2 --seed 94812 --workers 24
        steer turns.pt release --release --across --paired --clearance \
            --steps 68 --stop-after 16 --groups 256 --elites 9 --sigma .121 \
            --seed 94821 --retain .39 --strength .32 --exit-speed 9.88
        ramp brake.pt --runout-speed 10.45 --from-speed 6.05 --steps 144 \
            --groups 2048 --elites 9 --sigma .020 --floor .14 --strength .046 \
            --retain .62 --seed 94131 --regularization .052 --save-every 8 --stop-after 112
        finish release/mean-16.pt ramp/model-112.pt 9.79 .285 1
        python -m skiing.training.select runout runout.pt finish/model-{64,72,80,88,96}.pt \
            --trials 0 --workers 24 --seed 95541 \
            --speeds 9.3 9.5 9.65 9.75 9.8 9.85 9.9 9.95 10 10.1
        ski train g1 hockey-stop grip-flat --input runout.pt --envs 4096 \
            --linked --paired --refine --stance --hold --joint-margin \
            --steps 80 --groups 128 --elites 8 \
            --sigma .005 --floor .11 --strength .04 --retain .29 --seed 94877 \
            --regularization .08 --save-every 8
        # The speed after carving depends on the turns the student learned.
        # Fit the final brake on its own entries, then check both directions.
        python -m skiing.training.select runout glide-speed.pt runout.pt grip-flat/model-{64,72,80}.pt \
            --trials 0 --workers 24 --speeds 8.4 8.6 8.8 9 9.2 9.4 9.6 9.8 10 --seed 95551
        ski train g1 hockey-stop tune --input glide-speed.pt --envs 4096 \
            --linked --paired --refine --feedback --steps 80 --groups 128 --elites 8 \
            --sigma .0032 --floor .1 --strength .04 --retain .42 --seed 94878 \
            --regularization .05 --save-every 8
        python -u -m skiing.training.inertia tune/model-80.pt measured.pt --envs 4096 \
            --strength .05 --seed 95851
        python -m skiing.training.select runout settled.pt measured.pt glide-speed.pt \
            tune/model-{48..80..8}.pt --trials 0 --play-trials 6 --workers 24 --seed 95552 \
            --speed-offsets -.1 -.075 -.05 -.025 0 .025 .05 .075 .1
        ;;
    t2)
        landing jump-base.pt recovery --distance 19.25 --steps 88 --stop-after 48 \
            --sigma .19 --groups 512 --seed 90117
        steer recovery/best-48.pt turns --ski-heading --steps 128 --stop-after 104 --groups 1024 \
            --elites 14 --sigma .136 --seed 93521 --retain .32
        landing recovery/best-48.pt balance-flat --paired --strength .39 --groups 64 \
            --elites 7 --sigma .124 --retain .31 --steps 88 --stop-after 72 --seed 90517
        steer balance-flat/model-72.pt curve --refine --start-from turns/model-104.pt \
            --wide --clearance --paired --steps 100 --stop-after 16 --groups 128 \
            --elites 8 --sigma .039 --seed 93617 --retain .33 --strength .34
        steer balance-flat/model-72.pt first --start-from curve/mean-16.pt \
            --onset 16 --exit-speed 11.13 --wide --ski-heading --clearance --paired \
            --steps 112 --stop-after 72 --groups 256 --elites 9 --sigma .09 \
            --seed 94732 --retain .39 --strength .29
        python -m skiing.training.handoff first/model-72.pt start.pt \
            --alternates first/mean-72.pt first/{model,mean}-64.pt --seed 94801
        steer start.pt engage --start-from "$g1/curve/model-80.pt" --wide --engage \
            --ski-heading --clearance --paired --steps 96 --groups 256 \
            --elites 10 --sigma .112 --seed 94914 --retain .37 --strength .168 --exit-speed 12.90
        # T2 has less waist roll than G1. Also refine its own first turns
        # over the full approach, retaining the clean starting point.
        steer start.pt press --wide --engage --refine --ski-heading --clearance --paired \
            --steps 72 --groups 256 --elites 10 --sigma .052 --seed 94920 \
            --retain .35 --strength .125 --exit-speed 12.90
        python -m skiing.training.handoff start.pt second.pt --turn 2 \
            --alternates engage/{model,mean}-{48,64,80,96}.pt \
            press/{model,mean}-{8,16,24,32,40,48,56,64,72}.pt \
            --exit-speed 15.8 --trials 2 --workers 24 --seed 94802
        steer second.pt linked --extend --clearance --paired --ski-heading \
            --steps 96 --groups 256 --elites 10 --sigma .097 \
            --seed 94915 --retain .35 --strength .198 --exit-speed 11.4
        steer second.pt compact --start-from linked/model-56.pt --extend --compact \
            --clearance --paired --ski-heading --steps 80 --groups 256 --elites 10 \
            --sigma .055 --seed 94922 --retain .35 --strength .12 --exit-speed 10.65
        python -m skiing.training.handoff linked/mean-96.pt turns.pt --turn 4 \
            --alternates linked/{model,mean}-{32,56,72,88}.pt linked/model-96.pt \
            compact/{model,mean}-{8,16,24,32,40,48,56,64,72,80}.pt \
            --recoveries balance-flat/{best,model}-{8,24,40,56,72}.pt \
            --blend .3 .5 1 --exit-speed 11.1 --trials 2 --seed 94805 --workers 24
        steer turns.pt release --release --across --paired --clearance \
            --steps 84 --stop-after 24 --groups 256 --elites 9 --sigma .105 --seed 94917 \
            --retain .39 --strength .17 --exit-speed 9.77
        python -m skiing.training.handoff release/mean-16.pt exit.pt --glide \
            --alternates release/mean-{8,24}.pt release/model-{8,16,24}.pt \
            --recoveries balance-flat/{best,model}-{8,24,40,56,72}.pt \
            --blend .3 .5 1 --exit-speed 10.35 --trials 4 --workers 24 --seed 94806
        ramp brake.pt --runout-speed 10.9 --from-speed 6.55 --steps 152 \
            --groups 2048 --elites 10 --sigma .024 --floor .15 --strength .042 \
            --retain .62 --seed 94132 --regularization .052 --save-every 8 --stop-after 104
        finish exit.pt ramp/model-104.pt 9.86 .17 102
        python -m skiing.training.select runout threshold.pt finish/model-{64,72,80,88,96}.pt \
            --trials 0 --workers 24 --seed 95542 \
            --speeds 9.86 9.1 9.3 9.5 9.65 9.75 9.8 9.9 10 10.1 10.25 10.4
        settle threshold.pt 94880
        # Train on earlier entries so the skier can pivot soon after edge release.
        python -u -m skiing.training.inertia settle/model-56.pt early.pt --envs 4096 \
            --speed 10.82 --strength .12 --seed 95852
        ski train t2 hockey-stop pivot-clear --input early.pt --envs 4096 \
            --linked --paired --refine --feedback --clearance --joint-margin \
            --steps 112 --groups 256 --elites 9 --sigma .012 --floor .1 \
            --strength .018 --retain .43 --seed 95009 --regularization .05 --save-every 8
        python -m skiing.training.select runout runout.pt early.pt pivot-clear/model-{72..112..8}.pt \
            --trials 0 --play-trials 5 --seed 95554 --workers 24 \
            --speed-offsets -.24 -.16 -.12 -.08 -.04 0 .04 .08 .12
        paired_pivot 95013 .015
        python -m skiing.training.merge linked-stop.pt combined.pt --take ground ground.pt
        ;;
    h2)
        landing safe.pt recovery --distance 18.5 --steps 80 --stop-after 32 \
            --sigma .185 --groups 512 --seed 90118
        landing recovery/best-32.pt balance-flat --paired --strength .34 --groups 64 \
            --elites 7 --sigma .130 --retain .36 --steps 80 --stop-after 56 --seed 90518
        steer balance-flat/model-56.pt first --start-from "$g1/curve/model-80.pt" \
            --onset 21 --exit-speed 11.12 --wide --ski-heading --clearance --paired \
            --steps 112 --stop-after 72 --groups 256 --elites 9 --sigma .109 \
            --seed 94743 --retain .39 --strength .24
        python -m skiing.training.handoff first/mean-72.pt start.pt \
            --alternates first/model-72.pt first/{model,mean}-{64,56,48,40,32}.pt \
            --recoveries balance-flat/{best,model}-{8,16,24,32,40,48,56}.pt \
            --blend .25 .5 1 --exit-speed 16.4 --trials 2 --seed 94803 --workers 24
        # Establish early edge pressure, then match the exit speeds across
        # landings before training the shorter turns on level snow.
        steer start.pt engage --start-from "$g1/curve/model-80.pt" --wide --engage \
            --ski-heading --clearance --paired --steps 112 --stop-after 80 --groups 256 \
            --elites 10 --sigma .108 --seed 94916 --retain .38 --strength .15 --exit-speed 12.7
        python -m skiing.training.merge engage/model-64.pt shifty-best.pt \
            --take recovery:shifty balance-flat/best-8.pt
        python -m skiing.training.merge engage/model-64.pt shifty-mean.pt \
            --take recovery:shifty balance-flat/model-8.pt
        python -m skiing.training.handoff engage/model-64.pt second.pt \
            --alternates shifty-best.pt shifty-mean.pt engage/mean-64.pt \
            engage/{model,mean}-{72,80}.pt --exit-speed 16.4 --trials 3 --seed 94804
        steer second.pt linked --extend --clearance --paired --ski-heading \
            --steps 108 --groups 256 --elites 10 --sigma .088 \
            --seed 94813 --retain .35 --strength .22 --exit-speed 11.35
        python -m skiing.training.handoff linked/mean-108.pt turns.pt --turn 4 \
            --alternates linked/{model,mean}-{40,48,56,64,72,88,104}.pt \
            --exit-speed 12.3 --trials 2 --seed 94814
        # Check whether a gentler recovery after a spin brings the entry
        # speed closer to that of the other landings.
        for candidate in turns linked/model-56 linked/model-72; do
            python -m skiing.training.merge "$candidate.pt" "spin-${candidate##*/}.pt" \
                --recovery-mix .2 --take recovery:360 balance-flat/best-40.pt
        done
        python -m skiing.training.handoff turns.pt approach.pt --turn 4 \
            --alternates spin-turns.pt spin-model-{56,72}.pt \
            --exit-speed 12.8 --trials 3 --seed 94817
        # H2 still carries too much speed at the fourth edge change.
        # Learn two more arcs on the flat before releasing into the pivot.
        steer approach.pt final-pair --extend --clearance --paired --ski-heading \
            --steps 86 --groups 256 --elites 10 --sigma .068 \
            --seed 94815 --retain .35 --strength .18 --exit-speed 9.6
        python -m skiing.training.handoff final-pair/mean-86.pt final-turns.pt --turn 6 \
            --alternates final-pair/{model,mean}-{16,24,32,40,48,56,64,72,80}.pt \
            --recoveries balance-flat/{best,model}-{24,32,40,48,56}.pt \
            --blend .15 .3 .5 .6 1 --exit-speed 9.95 --trials 4 --workers 32 --seed 94816
        steer final-turns.pt release --release --across --paired --clearance \
            --steps 84 --stop-after 32 --groups 256 --elites 9 --sigma .124 \
            --seed 94823 --retain .39 --strength .205 --exit-speed 8.95
        python -m skiing.training.merge final-turns.pt exit.pt \
            --take release release/model-32.pt
        ramp safe.pt --runout-speed 11.7 --from-speed 6.6 --steps 168 \
            --groups 2048 --elites 11 --sigma .028 --floor .14 --strength .038 \
            --retain .64 --seed 94133 --regularization .043 --save-every 8 --stop-after 64
        ski train h2 hockey-stop fast --input ramp/model-64.pt --envs 4096 \
            --from-speed 8.8 --runout-speed 10.85 --steps 124 --stop-after 48 \
            --groups 2048 --elites 6 --retain .87 --sigma .013 --floor .14 \
            --strength .046 --seed 94134 --save-every 8 --regularization .044
        finish exit.pt fast/model-48.pt 8.91 .18 3
        ski train h2 hockey-stop pivot-flat --input finish/model-96.pt --envs 4096 \
            --linked --paired --refine --steps 112 --groups 512 --elites 7 \
            --sigma .025 --floor .12 --strength .035 --retain .39 --seed 94999 \
            --regularization .05 --save-every 8
        # Fit the loaded pivot first, before optimizing the longer hold.
        ski train h2 hockey-stop pivot-safe --input pivot-flat/model-80.pt --envs 4096 \
            --linked --paired --refine --joint-margin --steps 96 --groups 256 --elites 9 \
            --sigma .025 --floor .12 --strength .015 --retain .42 --seed 95004 \
            --regularization .05 --save-every 8
        ski train h2 hockey-stop pivot-clear --input pivot-safe/model-64.pt --envs 4096 \
            --linked --paired --refine --feedback --clearance --joint-margin \
            --steps 112 --groups 256 --elites 10 --sigma .014 --floor .13 \
            --strength .015 --retain .4 --seed 95011 --regularization .05 --save-every 8
        # Keep the same edge release used to fit the speed estimator.
        python -m skiing.training.select runout transfer.pt \
            pivot-clear/model-{112,104,96,88,80,72}.pt \
            --trials 0 --landing-trials 4 --workers 24 --seed 95543 \
            --speeds 8.91 8.65 8.8 8.85 8.95 9 9.1 9.2 9.4
        settle transfer.pt 94879 --clearance
        python -m skiing.training.select runout runout.pt transfer.pt settle/model-{40,48,56,64}.pt \
            --trials 0 --play-trials 5 --seed 95553 --workers 24 \
            --speed-offsets -.1 -.075 -.05 -.025 0 .025 .05 .075 .1
        paired_pivot 95014 .01 --recovery-blends .05 .1 .15 .25 .5 1
        # H2 can start sliding again several seconds after the pivot.
        # Score both skis through the end of the flat on every proposal.
        ski train h2 hockey-stop flat-hold --input linked-stop.pt --envs 4096 \
            --linked --paired --both-sides --refine --tracking --hold full \
            --joint-margin --clearance --snow-margin .006 --save-every 8 \
            --steps 104 --groups 64 --elites 6 --sigma .0042 --floor .10 \
            --strength .01 --retain .33 --seed 95123 --regularization .06
        python -m skiing.training.select runout parked-stop.pt flat-hold/model-{64..104..8}.pt \
            --trials 0 --play-trials 5 --seed 95623 --workers 32 \
            --speed-offsets 0 --recovery-blends .025 .05 .1 .2
        python -m skiing.training.merge parked-stop.pt combined.pt --take ground ground.pt
        ;;
    *) echo "Unknown robot $robot" >&2; exit 2 ;;
esac
