#!/bin/sh
# Runs groups whose every process has a machine of its own: a container with its own address on a network that no other
# computer can reach. `make test-machines` builds the programs and calls this with the folder that holds them.
#
#   run.sh PROGRAMS [TEST...]
#
# It needs a running Docker, fetches nothing, and removes what it starts. What the machines said is in PROGRAMS/logs.
set -u
programs=$1
shift
docker=${DOCKER:-docker}
name=elisa-machines-$$
logs=$programs/logs
failures=0
secret=correct-horse-battery-staple

if ! "$docker" info >/dev/null 2>&1; then
    echo "test-machines: NOT RUN: no Docker answers here. Start one, or name its command with DOCKER=." >&2
    exit 2
fi

cleaned() {
    found=$("$docker" ps -aq --filter "label=$name")
    [ -z "$found" ] || "$docker" rm -f -v $found >/dev/null 2>&1
    "$docker" network rm "$name" >/dev/null 2>&1
    "$docker" volume rm "$name" >/dev/null 2>&1
    "$docker" image rm "$name" >/dev/null 2>&1
}
trap cleaned EXIT
trap 'exit 130' INT TERM

rm -rf "$logs"
mkdir -p "$logs/shared" "$programs/image/tmp" "$programs/image/shared" || exit 1
for program in group ridge population blocks ridge_train network; do cp "$programs/$program" "$programs/image/" || exit 1; done
COPYFILE_DISABLE=1 tar -C "$programs/image" -cf - . | "$docker" import - "$name" >/dev/null || exit 1
"$docker" network create --internal "$name" >/dev/null || exit 1
"$docker" volume create "$name" >/dev/null || exit 1

# machine SET RANK SIZE PROGRAM ARGUMENTS...: start one machine. `settings` holds further options for it, and `slowly`,
# where it is set, what `network` does first.
settings=
slowly=
machine() {
    group=$1 rank=$2 size=$3 program=$4
    shift 4
    "$docker" run -d --pull=never --name "$name-$group-$rank" --label "$name" --network "$name" --cap-add NET_ADMIN \
        -v "$name:/shared" -e RANK="$rank" -e WORLD_SIZE="$size" -e MASTER_ADDR="$name-$group-0" $settings "$name" \
        ${slowly:+/network eth0 $slowly} "/$program" "$@" >/dev/null || failed "$group: rank $rank did not start"
}

# machines SET SIZE PROGRAM ARGUMENTS...: start all machines of a group.
machines() {
    of=$1 all=$2
    shift 2
    for each in $(seq 0 $((all - 1))); do machine "$of" "$each" "$all" "$@"; done
}

failed() {
    echo "  FAILED: $*"
    failures=$((failures + 1))
}

# ended SET RANK STATUS [TEXT]: the machine ends with STATUS, having said TEXT.
ended() {
    status=$("$docker" wait "$name-$1-$2")
    "$docker" logs "$name-$1-$2" >"$logs/$1-$2" 2>&1
    [ "$status" = "$3" ] || failed "$1: rank $2 ended with $status, not $3: $(cat "$logs/$1-$2")"
    [ $# -lt 4 ] || grep -q "$4" "$logs/$1-$2" || failed "$1: rank $2 did not say '$4': $(cat "$logs/$1-$2")"
}

# agreed SET SIZE: every machine succeeds, and all that print a result print the same.
agreed() {
    for each in $(seq 0 $(($2 - 1))); do ended "$1" "$each" 0; done
    found=$(for each in $(seq 0 $(($2 - 1))); do tail -n 1 "$logs/$1-$each"; done | sed 's/^rank [0-9]*: //' | sort -u)
    [ -n "$found" ] && [ "$(echo "$found" | wc -l)" -eq 1 ] || failed "$1: the machines disagree: $found"
    echo "  $1: $found"
}

# ready SET RANK: wait until the machine has joined its group.
ready() {
    for _ in $(seq 150); do
        ! "$docker" logs "$name-$1-$2" 2>&1 | grep -q ready || return 0
        sleep 0.2
    done
    failed "$1: rank $2 never began"
}

test_results() {
    echo "The transport and every kind of training on 2, 3, 4 and 8 machines"
    for size in 2 3 4 8; do
        machines "group$size" $size group results
        machines "ridge$size" $size ridge fit
        machines "population$size" $size population
        machines "blocks$size" $size blocks train /tmp/network
        for kind in group ridge population blocks; do agreed $kind$size $size; done
    done
}

# A delay in microseconds, bytes a second or 0 for no limit, and how many of a hundred packets are lost.
networks="1000-0-0 20000-0-0 100000-0-0 5000-2000000-0 2000-0-2"

# The slow groups run beside the other tests, since they mostly wait. `test_slowness` hears from them at the end.
test_slow() {
    for network in $networks; do
        slowly=$(echo "$network" | tr - ' ')
        machines "slow$network" 4 group results
    done
    slowly=
}

test_slowness() {
    echo "The same bits over slow, narrow and faulty networks (delay in microseconds, bytes a second, losses in a hundred)"
    for network in $networks; do agreed "slow$network" 4; done
}

test_joining() {
    echo "Machines that come in any order, late, twice, wrongly or not at all"
    settings="-e GROUP_TIMEOUT=12"
    machine order 2 3 group results
    machine order 1 3 group results
    sleep 3
    machine order 0 3 group results
    settings="-e GROUP_TIMEOUT=3"
    machine absent 0 3 group results
    machine absent 1 3 group results
    machine headless 1 2 group results
    settings="-e GROUP_TIMEOUT=3 -e MASTER_ADDR=192.0.2.1"
    machine nowhere 1 2 group results
    settings="-e GROUP_TIMEOUT=6"
    machine sizes 0 2 group results
    machine sizes 1 3 group results
    machine ranks 0 2 group results
    machine ranks 7 2 group results
    machine twice 0 3 group results
    machine twice 1 3 group results
    sleep 1
    settings="-e GROUP_TIMEOUT=6 -e RANK=1"
    machine twice 9 3 group results
    sleep 1
    settings="-e GROUP_TIMEOUT=6"
    machine twice 2 3 group results
    settings="-e GROUP_TIMEOUT=12"
    machine stranger 0 2 group results
    settings=
    sleep 1
    machine stranger 8 2 group stranger "$name-stranger-0" "GET / HTTP/1.0"
    machine stranger 9 2 group stranger "$name-stranger-0"
    sleep 1
    settings="-e GROUP_TIMEOUT=12"
    machine stranger 1 2 group results
    settings="-e GROUP_TIMEOUT=60 -e GIVE_UP_AFTER=1"
    machine cancelled 0 2 group results
    settings=
    agreed order 3
    ended absent 0 3 "only 1 of the 2 other processes connected"
    ended absent 1 3 "rank 0 refused: only 1 of the 2 other processes connected"
    ended headless 1 3 "the name of rank 0's machine could not be looked up"
    ended nowhere 1 3 "could not reach rank 0 before the timeout"
    ended sizes 0 3 "a process joined as one of 3 processes, but this group has 2"
    ended sizes 1 3 "rank 0 refused: a process joined as one of 3 processes, but this group has 2"
    ended ranks 7 3 "rank must be below its size"
    ended ranks 0 3 "only 0 of the 1 other processes connected"
    ended twice 9 3 "rank 0 refused: two processes claimed rank 1"
    agreed twice 3
    ended stranger 8 0
    ended stranger 9 0
    agreed stranger 2
    ended cancelled 0 3 "after 1.[0-9] s: the group was given up"
}

test_names() {
    echo "Machines whose own name stands for a loopback address on them, as on Debian"
    settings="-e GROUP_TIMEOUT=6 --add-host host:127.0.1.1 -e MASTER_ADDR=host"
    machine alone 0 2 group results
    settings="$settings -e ELISA_GROUP_SECRET=$secret"
    machine shared 0 3 group results
    "$docker" exec -d -e RANK=1 "$name-shared-0" /group results
    settings="-e GROUP_TIMEOUT=6 -e ELISA_GROUP_SECRET=$secret"
    machine shared 2 3 group results
    settings=
    ended alone 0 3 "it listened at a loopback address, which other machines cannot reach"
    ended shared 0 0
    ended shared 2 0
}

test_secrets() {
    echo "Machines that know the group's secret, and others"
    settings="-e GROUP_TIMEOUT=6 -e ELISA_GROUP_SECRET=$secret"
    machine secret 0 3 group results
    sleep 1
    settings="-e GROUP_TIMEOUT=6 -e RANK=1 -e ELISA_GROUP_SECRET=another-secret-altogether"
    machine secret 8 3 group results
    settings="-e GROUP_TIMEOUT=6 -e RANK=2"
    machine secret 9 3 group results
    sleep 1
    settings="-e GROUP_TIMEOUT=6 -e ELISA_GROUP_SECRET=$secret"
    machine secret 1 3 group results
    machine secret 2 3 group results
    # Without a secret nobody listens where the group has no need of it.
    machine open 0 2 group results
    settings="-e GROUP_TIMEOUT=6"
    machine closed 0 2 group results
    settings=
    sleep 1
    ! "$docker" exec "$name-closed-0" /group stranger 127.0.0.1 || failed "closed: rank 0 listens on every address"
    "$docker" exec "$name-open-0" /group stranger 127.0.0.1 || failed "open: rank 0 does not listen on every address"
    ended secret 8 3 "rank 0 refused: .* does not know the group's secret"
    ended secret 9 3 "one process was given no secret"
    agreed secret 3
}

test_losses() {
    echo "Machines and connections that are lost in the middle of a sum"
    gone="closed its connection\|did not answer\|stopped answering"
    settings="-e GROUP_TIMEOUT=4"
    machine cut 0 3 group sums 4000000
    machine cut 1 3 group sums 4000000 2
    machine cut 2 3 group sums 4000000
    for loss in killed stopped silent; do machines $loss 4 group sums 4000000; done
    settings=
    for loss in killed stopped silent; do ready $loss 2; done
    "$docker" kill "$name-killed-2" >/dev/null
    "$docker" pause "$name-stopped-2" >/dev/null
    "$docker" exec "$name-silent-2" /network eth0 0 0 100
    for rank in 0 1 2; do ended cut $rank 3 "$gone"; done
    for loss in killed stopped silent; do
        for rank in 0 1 3; do ended $loss $rank 3 "$gone"; done
    done
    "$docker" unpause "$name-stopped-2" >/dev/null
    ended stopped 2 3 "$gone"
    ended silent 2 3 "$gone"
    echo "  every machine ended with an error, and none with a wrong sum"
}

# trainer SET RANK SIZE CHECKPOINT OPTIONS...: start a machine that teaches a ridge learner its part of the rows.
trainer() {
    of=$1 at=$2 all=$3 checkpoint=$4
    shift 4
    machine "$of" "$at" "$all" ridge_train "$rows" "$checkpoint" --penalty 0.5 --save-every 1024 --machines "$all" --rank "$at" \
        --address "$name-$of-0" --timeout 20 --resume "$@"
}

test_recovery() {
    echo "Ridge training on several machines, one of which is lost and comes back"
    machine rows 0 1 ridge rows /shared/rows 450 6000
    ended rows 0 0
    for rank in 0 1 2; do machine own $rank 3 ridge rows "/shared/own-$rank" 450 6000 3 $rank; done
    machine single 0 1 ridge_train /shared/rows /shared/single --penalty 0.5 --processes 3
    ended single 0 0
    for rank in 0 1 2; do ended own $rank 0; done
    rows=/shared/rows
    for rank in 0 1 2; do trainer calm $rank 3 /shared/calm; done
    # A state takes this network seconds, so all of these are lost in the middle of the merge. The machines of the first
    # two trainings come back with their own disk. That of the third is replaced by a new one, which finds the part of
    # the lost one on the disk they share.
    slowly="0 150000 0"
    for rank in 0 1 2; do
        rows=/shared/rows
        trainer second $rank 3 /tmp/model
        trainer replaced $rank 3 /shared/replaced
        rows=/shared/own-$rank
        trainer first $rank 3 /shared/first --own-rows
    done
    slowly=
    sleep 5
    "$docker" kill "$name-second-2" "$name-replaced-2" "$name-first-0" >/dev/null || failed "a machine had finished before it was to be lost"
    "$docker" rm "$name-replaced-2" >/dev/null
    sleep 1
    "$docker" start "$name-second-2" "$name-first-0" >/dev/null
    rows=/shared/rows
    trainer replaced 2 3 /shared/replaced
    for training in calm first second replaced; do for rank in 0 1 2; do ended $training $rank 0; done; done
    for loss in second-1 replaced-1 first-1; do
        grep -q "a machine was lost while the parts were merged" "$logs/$loss" || failed "$loss did not notice that a machine was lost"
    done
    "$docker" cp "$name-single-0:/shared/." "$logs/shared" >/dev/null
    "$docker" cp "$name-second-0:/tmp/model" "$logs/shared/second" >/dev/null
    for training in calm first second replaced; do
        cmp "$logs/shared/single" "$logs/shared/$training" || failed "$training: another checkpoint than one machine's"
    done
    ! ls "$logs/shared" | grep part || failed "a part was left behind"
    echo "  four trainings, three of them interrupted: the bytes of one machine's checkpoint"
}

test_checkpoints() {
    echo "One network that goes on from its checkpoint on another number of machines"
    machines written 4 blocks train /shared/network
    agreed written 4
    machines fewer 2 blocks resume /shared/network
    machines more 8 blocks resume /shared/network
    machines same 4 blocks resume /shared/network
    agreed fewer 2
    agreed more 8
    agreed same 4
}

[ $# -gt 0 ] || set -- slow results joining names secrets losses recovery checkpoints slowness
for test in "$@"; do "test_$test"; done
[ $failures -eq 0 ] || { echo "test-machines: $failures checks failed; see $logs" >&2; exit 1; }
echo "test-machines: all passed"
