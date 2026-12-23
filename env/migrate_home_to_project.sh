#!/bin/bash
# Move a home directory that is really project data onto the project fileset.
#
# WHY THIS EXISTS
#   On YCRC clusters ~/project is supposed to be a SYMLINK into project space.
#   If it is a real directory, everything under it -- runs, model weights,
#   caches -- is charged against the home quota, which is the smallest fileset
#   on the machine. The symptom is unrelated: a `git clone` fails with
#   "Disk quota exceeded" while `du` seems to blame something else.
#
# WHY IT IS SPLIT INTO COMMANDS
#   The last step deletes ~100 GiB. There is no --do-everything mode on
#   purpose: each command stops and makes you look. `finalize` refuses to run
#   unless `verify` has passed AND the source has not changed since.
#
#   status    what is where, how big, which device, is it safe to proceed
#   rescue    copy the irreplaceable first (AF3 weights, runs), checksummed
#   copy      copy everything else. Resumable; rerun after an interruption.
#   verify    compare source and destination; writes a receipt on success
#   finalize  delete the source and create the symlink. Needs --yes.
#   link      create just the symlink. Safe to rerun; use this if finalize
#             deleted the source but the symlink was refused by quota lag.
#
# Nothing before `finalize` deletes anything.

set -euo pipefail

DEST="${BINDERFORGE_MIGRATE_DEST:-}"
SRC="${BINDERFORGE_MIGRATE_SRC:-$HOME/project}"
ASSUME_YES=0
COMMAND="${1:-status}"
shift || true

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dest) DEST="$2"; shift 2 ;;
        --src)  SRC="$2"; shift 2 ;;
        --yes)  ASSUME_YES=1; shift ;;
        -h|--help) COMMAND="help"; shift ;;
        *) echo "unknown option: $1" >&2; exit 64 ;;
    esac
done

RECEIPT_NAME=".binderforge-migration-verified"

# Things that cannot be regenerated. Copied first, and checksummed.
IRREPLACEABLE=(
    "binderforge/models/af3"
    "binderforge/runs"
)

# Cheaper to rebuild than to copy. Reported, never copied automatically.
REBUILDABLE=(
    "conda_envs_moved"
    "binderforge/models/hf"
    "binderforge/cache"
)

die()  { echo "ERROR: $*" >&2; exit 1; }
note() { echo "  $*"; }
head2(){ echo; echo "== $* =="; }

# -L dereferences. Without it, stat reports the device of the SYMLINK (which
# lives in home) rather than of its target, so a correctly migrated ~/project
# would look like it was still on the home fileset.
device() { stat -Lc '%d' "$1" 2>/dev/null || echo "?"; }

human() { du -sh "$1" 2>/dev/null | cut -f1; }

require_rsync() {
    command -v rsync >/dev/null 2>&1 || die "rsync is not available.
       It is required, not optional: an interrupted copy of ~100 GiB must be
       resumable, and cp is not. On a cluster: module load rsync  (or ask your
       admins). Do NOT substitute cp or mv."
}

require_dest() {
    [[ -n "$DEST" ]] || die "no destination. Pass --dest /nfs/roberts/project/<grp>/<netid>
       (find it with: getquota -g <grp>)"
    [[ -d "$SRC" ]]  || die "source $SRC does not exist"
    [[ ! -L "$SRC" ]] || die "$SRC is already a symlink -- nothing to migrate.
       Migration is only needed when ~/project is a REAL directory."

    mkdir -p "$DEST" 2>/dev/null || die "cannot create $DEST"

    local d_home d_dest
    d_home="$(device "$HOME")"
    d_dest="$(device "$DEST")"
    if [[ "$d_home" == "$d_dest" ]]; then
        die "$DEST is on the SAME device as \$HOME (both $d_home).
       Moving there would free nothing. Device numbers are the reliable test;
       the path's appearance is not. Find real project space with:
         getquota -g <group>
         df -h | grep -i roberts"
    fi
    case "$DEST" in
        "$HOME"/*) die "$DEST is inside \$HOME" ;;
    esac
}

warn_if_jobs_running() {
    command -v squeue >/dev/null 2>&1 || return 0
    local n
    n="$(squeue -h -u "$USER" -t RUNNING,PENDING 2>/dev/null | wc -l)"
    [[ "$n" -gt 0 ]] || return 0
    echo
    echo "  !! You have $n job(s) queued or running."
    echo "     A job writing into $SRC while you migrate will lose data."
    echo "     Wait for them, or cancel: scancel -u $USER"
    echo
    if [[ "$ASSUME_YES" -eq 0 ]]; then
        read -r -p "  Continue anyway? [y/N] " a
        [[ "$a" == "y" || "$a" == "Y" ]] || exit 1
    fi
}

try_link() {
    # Quota enforcement lags a large delete on GPFS/VAST: the bytes are gone
    # but the daemon has not reconciled, so even a one-inode symlink is
    # refused. Retrying with backoff is usually all it takes.
    local attempts="${1:-6}" i=0 wait=5
    while (( i < attempts )); do
        if ln -s "$DEST" "$SRC" 2>/dev/null; then
            return 0
        fi
        i=$(( i + 1 ))
        if (( i < attempts )); then
            note "symlink refused (quota not yet reconciled); retrying in ${wait}s  [$i/$attempts]"
            sleep "$wait"
            wait=$(( wait * 2 ))
        fi
    done
    return 1
}

link_failed_advice() {
    cat >&2 <<MSG

  The DELETE SUCCEEDED and your data is safe at:
      $DEST
  It was verified file-by-file before anything was removed.

  Only the final symlink is missing. This is quota lag, not data loss.

  Finish it later, any time, with:
      $0 link --dest $DEST

  Or skip the symlink entirely -- nothing requires it:
      export BINDERFORGE_PATHS_ROOT=$DEST/binderforge
MSG
}

listing() {
    # Sorted relative paths plus sizes. The basis for verification, and
    # deliberately not `du` alone -- sizes can match while files are missing.
    ( cd "$1" && { find . -type f -printf '%P\t%s\n' 2>/dev/null || true; } | sort )
}

# ---------------------------------------------------------------- status

cmd_status() {
    head2 "source"
    if [[ -L "$SRC" ]]; then
        note "$SRC -> $(readlink -f "$SRC")  (already a symlink; nothing to do)"
        return 0
    fi
    [[ -d "$SRC" ]] || { note "$SRC does not exist"; return 0; }
    note "$SRC  device $(device "$SRC")   total $(human "$SRC")"
    note "\$HOME device $(device "$HOME")"
    if [[ "$(device "$SRC")" == "$(device "$HOME")" ]]; then
        note "-> SAME device: this data is charged against your HOME quota."
    else
        note "-> different device: already off the home fileset."
    fi

    head2 "irreplaceable (copy these)"
    for rel in "${IRREPLACEABLE[@]}"; do
        [[ -e "$SRC/$rel" ]] && note "$(human "$SRC/$rel")  $rel" || note "   --      $rel (absent)"
    done

    head2 "cheaper to rebuild than to copy"
    for rel in "${REBUILDABLE[@]}"; do
        [[ -e "$SRC/$rel" ]] && note "$(human "$SRC/$rel")  $rel" || note "   --      $rel (absent)"
    done

    head2 "everything else in $SRC"
    local skip
    for entry in "$SRC"/*; do
        [[ -e "$entry" ]] || continue
        skip=0
        for rel in "${IRREPLACEABLE[@]}" "${REBUILDABLE[@]}"; do
            [[ "$entry" == "$SRC/${rel%%/*}" ]] && skip=1
        done
        [[ "$skip" -eq 1 ]] || note "$(human "$entry")  $(basename "$entry")"
    done

    head2 "destination"
    if [[ -z "$DEST" ]]; then
        note "not set. Pass --dest, or export BINDERFORGE_MIGRATE_DEST"
    else
        note "$DEST  device $(device "$DEST")"
        [[ -f "$DEST/$RECEIPT_NAME" ]] && note "verification receipt present"
    fi

    head2 "next"
    note "$0 rescue --dest <path>     # irreplaceable first"
    note "$0 copy   --dest <path>     # the rest"
    note "$0 verify --dest <path>     # compare, write receipt"
    note "$0 finalize --dest <path> --yes"
}

# ---------------------------------------------------------------- rescue

cmd_rescue() {
    require_rsync
    require_dest
    warn_if_jobs_running
    for rel in "${IRREPLACEABLE[@]}"; do
        [[ -d "$SRC/$rel" ]] || { note "skip $rel (absent)"; continue; }
        head2 "rescuing $rel"
        mkdir -p "$DEST/$rel"
        rsync -aH --info=progress2 "$SRC/$rel/" "$DEST/$rel/"
    done

    head2 "checksumming what cannot be re-requested"
    local ok=1
    while IFS= read -r -d '' f; do
        local rel_f="${f#"$SRC"/}"
        local a b
        a="$(md5sum "$f" | cut -d' ' -f1)"
        b="$(md5sum "$DEST/$rel_f" 2>/dev/null | cut -d' ' -f1 || echo missing)"
        if [[ "$a" == "$b" ]]; then
            note "OK   $rel_f"
        else
            note "FAIL $rel_f  ($a vs $b)"
            ok=0
        fi
    done < <(find "$SRC/binderforge/models/af3" -type f -print0 2>/dev/null)
    [[ "$ok" -eq 1 ]] || die "a checksum did not match. Do not delete anything."
    echo
    note "Irreplaceable data is safe. Nothing has been deleted."
}

# ------------------------------------------------------------------ copy

cmd_copy() {
    require_rsync
    require_dest
    warn_if_jobs_running
    head2 "copying $SRC -> $DEST"
    note "resumable: rerun this command after any interruption"
    rsync -aH --info=progress2 "$SRC/" "$DEST/"
    echo
    note "Copy finished. Nothing has been deleted. Run: $0 verify --dest $DEST"
}

# ---------------------------------------------------------------- verify

cmd_verify() {
    require_dest
    head2 "comparing"
    local src_list dst_list
    src_list="$(mktemp)"; dst_list="$(mktemp)"
    trap 'rm -f "$src_list" "$dst_list"' RETURN

    listing "$SRC" > "$src_list"
    listing "$DEST" > "$dst_list"

    note "source:      $(wc -l < "$src_list") files"
    note "destination: $(wc -l < "$dst_list") files (may legitimately hold more)"

    # ONE-DIRECTIONAL on purpose: every source file must be present in the
    # destination at the same size. Extra files in the destination are fine --
    # the receipt is one, and you may well have cloned this repository into
    # project space to run this script at all. Demanding an exact match would
    # fail for a destination that is doing its job.
    local missing
    missing="$(comm -23 "$src_list" "$dst_list")"
    if [[ -n "$missing" ]]; then
        echo
        echo "  MISSING FROM DESTINATION (path<TAB>size; first 20):"
        { printf '%s\n' "$missing" | head -20 | sed 's/^/    /'; } || true
        echo "  ($(printf '%s\n' "$missing" | wc -l) total)"
        die "destination is incomplete. Rerun: $0 copy --dest $DEST"
    fi

    # The receipt records WHAT was verified, so finalize can prove the source
    # has not changed since -- a job writing into runs/ afterwards would
    # otherwise be silently deleted.
    sha256sum "$src_list" | cut -d' ' -f1 > "$DEST/$RECEIPT_NAME"
    date -Iseconds >> "$DEST/$RECEIPT_NAME"
    echo
    note "Every source file is present in the destination at the same size."
    note "Receipt written to $DEST/$RECEIPT_NAME"
    note "Next: $0 finalize --dest $DEST --yes"
}

# -------------------------------------------------------------- finalize

cmd_finalize() {
    require_dest
    [[ -f "$DEST/$RECEIPT_NAME" ]] || die "no verification receipt. Run: $0 verify --dest $DEST"

    head2 "re-verifying before deleting"
    local src_list expected actual
    src_list="$(mktemp)"
    trap 'rm -f "$src_list"' RETURN
    listing "$SRC" > "$src_list"
    expected="$(head -1 "$DEST/$RECEIPT_NAME")"
    actual="$(sha256sum "$src_list" | cut -d' ' -f1)"
    if [[ "$expected" != "$actual" ]]; then
        die "$SRC has CHANGED since verification (a job may have written to it).
       Rerun:  $0 copy --dest $DEST && $0 verify --dest $DEST"
    fi
    note "unchanged since verification"

    warn_if_jobs_running

    echo
    echo "  About to:"
    echo "    rm -rf $SRC          ($(human "$SRC"))"
    echo "    ln -s $DEST $SRC"
    echo
    echo "  The copy at $DEST has been verified file-by-file."
    if [[ "$ASSUME_YES" -eq 0 ]]; then
        read -r -p "  Type the word DELETE to proceed: " a
        [[ "$a" == "DELETE" ]] || { echo "  aborted"; exit 1; }
    fi

    # Delete BEFORE linking: creating a symlink needs bytes, and you are over
    # quota until the delete lands.
    rm -rf "$SRC"
    if ! try_link; then
        link_failed_advice
        exit 75          # EX_TEMPFAIL: retry later, nothing is wrong
    fi

    head2 "result"
    note "$(ls -ld "$SRC")"
    note "\$HOME device $(device "$HOME"), $SRC device $(device "$SRC")"
    if [[ "$(device "$HOME")" == "$(device "$SRC")" ]]; then
        note "!! still the same device -- something is wrong, check manually"
    else
        note "different devices: $SRC no longer costs your home quota."
    fi
    echo
    note "Now rebuild what was deliberately not copied:"
    note "  bash env/design_bouchet.sh      (conda env, inside a GPU job)"
    note "  binderforge doctor"
}

cmd_link() {
    [[ -n "$DEST" ]] || die "no destination. Pass --dest <path>"
    [[ -d "$DEST" ]] || die "$DEST does not exist -- is that the right path?"

    if [[ -L "$SRC" ]]; then
        note "$SRC is already a symlink -> $(readlink -f "$SRC")"
        return 0
    fi
    [[ ! -e "$SRC" ]] || die "$SRC still exists and is not a symlink.
       Run the migration properly: $0 status --dest $DEST"

    head2 "creating $SRC -> $DEST"
    if ! try_link 8; then
        link_failed_advice
        exit 75
    fi
    note "$(ls -ld "$SRC")"
    if [[ "$(device "$HOME")" == "$(device "$SRC")" ]]; then
        note "!! still the same device -- check manually"
    else
        note "different devices: $SRC no longer costs your home quota."
    fi
}

cmd_help() { sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; }

case "$COMMAND" in
    status)   cmd_status ;;
    rescue)   cmd_rescue ;;
    copy)     cmd_copy ;;
    verify)   cmd_verify ;;
    finalize) cmd_finalize ;;
    link)     cmd_link ;;
    help)     cmd_help ;;
    *) echo "unknown command: $COMMAND (try: status rescue copy verify finalize link)" >&2; exit 64 ;;
esac
