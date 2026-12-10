# Sourced by the numbered scripts. KIT is the work directory that holds pykt-toolkit/, ours_data/, ours_results/ and raw/.
: "${KIT:?set KIT to the work directory, e.g. export KIT=\$PWD/work (see README)}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python}"
CORE="assist2017 algebra2005 assist2009 nips_task34 ednet"
EXTRA="assist2012 bridge2algebra2006 xes3g5m"
SEQ="akt simplekt sparsekt qdkt"
# AS2009 has no clock; its arms are built from a copy whose events carry the raw order_id as time (asof_time).
srcdir() { [ "$1" = assist2009 ] && echo "$KIT/ours_data/assist2009_asof" || echo "$KIT/ours_data/$1"; }
export PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$KIT/.numba_cache}"
cd "$KIT"
