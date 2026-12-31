#!/bin/bash
# The packages of version 1.2. The lists that did not change come from the packages of version 1.1 (/ram/old/*.tar.gz, from our storage): only the names of six columns and the number of the version in their headers are new (rename.py).
#   pack.sh first      the 18 packages whose lists did not change. Needs nothing but version 1.1
#   pack.sh            the others, after rest.sh, which has put the new lists into /ram/v1.2 (a link from /data/v1.2). Then every file is checked
H=$(cd "$(dirname "$0")" && pwd); . /data/work/env12.sh; unset FLAT; cd /ram/v1.2 || exit 1; T=/ram/pack12; mkdir -p $T; NEW="real maps flat-real flat-changed flat-patchy-1-1024 flat-patchy-1025-2048"
if [ ! -e $T/unpacked ]; then
  for f in /ram/old/*.tar.gz; do n=$(basename $f .tar.gz); case " $NEW " in *" $n "*) ;; *) echo $f;; esac; done | xargs -P 20 -I{} tar xzf {} -C /ram/v1.2 && python $H/rename.py /ram/v1.2 90 && touch $T/unpacked || exit 1
fi
one() { local n=$1; shift; [ -e $T/$n.done ] || { tar --sort=name --owner=0 --group=0 --numeric-owner --mtime='2026-12-31 00:00Z' -cf - "$@" | gzip -n -6 > $T/$n.tar.gz && touch $T/$n.done; }; }      # name, then the folders or files
export -f one; export T
numbered() { ls $1 | awk -F'[_.]' -v a=$2 -v b=$3 '{n = ""; for (i = 1; i <= NF; i++) if ($i ~ /^[0-9]+$/) n = $i; if (n + 0 >= a && n + 0 <= b) print d "/" $0}' d=$1; }
{
echo "real real"; echo "maps maps"; echo "flat-real flat/real"
for s in abacus changed noise patchy r00 whole; do echo "mocks-$s mocks/$s"; done
echo "mocks-recipes $(ls -d mocks/r0[1-9] mocks/r1[0-4] | tr '\n' ' ')"
echo "mocks-ez-1-200 $(numbered mocks/ez 1 200 | tr '\n' ' ')"; echo "mocks-ez-201-400 $(numbered mocks/ez 201 400 | tr '\n' ' ')"
for s in abacus changed ns r00 whole; do echo "flat-$s flat/mocks/$s"; done
echo "flat-recipes $(ls -d flat/mocks/r0[1-9] flat/mocks/r1[0-4] | tr '\n' ' ')"; echo "flat-draws $(ls -d flat/mocks/d[0-9][0-9] | tr '\n' ' ')"; echo "flat-universes $(ls -d flat/mocks/w[0-9]* flat/mocks/u[0-9]* | tr '\n' ' ')"
echo "flat-ez-1-500 $(numbered flat/mocks/ez 1 500 | tr '\n' ' ')"; echo "flat-ez-501-1000 $(numbered flat/mocks/ez 501 1000 | tr '\n' ' ')"
echo "flat-patchy-1-1024 $(numbered flat/mocks/patchy 1 1024 | tr '\n' ' ')"; echo "flat-patchy-1025-2048 $(numbered flat/mocks/patchy 1025 2048 | tr '\n' ' ')"
} > $T/plan
if [ "$1" = first ]; then for n in $NEW; do sed -i "/^$n /d" $T/plan; done; fi
awk '{print $1, NF - 1}' $T/plan
while read -r line; do echo "$line"; done < $T/plan | xargs -P 26 -d '\n' -I{} bash -c 'one {}'
[ "$1" != first ] || { echo "$(date -u +%H:%M) packed: $(ls $T/*.tar.gz | wc -l) packages"; exit; }
cd $T; for f in *.tar.gz; do tar tzf $f | grep -v '/$'; done | sort > $T/inside; (cd /ram/v1.2; find . -type f ! -name SHA256SUMS ! -name README.md | sed 's|^\./||' | sort) > $T/there; cmp $T/inside $T/there && echo "every file is in one package: $(wc -l < $T/inside)"
(cd /ram/old; for f in *.tar.gz; do tar tzf $f | grep -v '/$'; done | sort) > $T/before; echo "files that version 1.1 did not have: $(comm -13 $T/before $T/inside | wc -l), files that are gone: $(comm -23 $T/before $T/inside | wc -l)"
du -ch *.tar.gz | sort -h | tail -8
echo "$(date -u +%H:%M) packed"
