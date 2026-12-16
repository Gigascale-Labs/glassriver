#!/bin/bash
# extract in batches of 4 papers. A batch with errors is retried once (INSERT OR IGNORE dedups), then stamped.
G=${G:?set G to the scratch gate directory}
cd "$(dirname "$0")/../.."
tries=0
for i in $(seq 1 14); do
  ids=$(python3 -c "
import sqlite3;c=sqlite3.connect('$G/work/work.sqlite')
print(' '.join(r[0] for r in c.execute('select arxiv_id from corpus where chunked_at is not null and extracted_at is null order by arxiv_id limit 4')))")
  [ -z "$ids" ] && break
  curl -s -m 5 -o /dev/null -w "%{http_code}" http://127.0.0.1:8311/v1/models | grep -q 200 || { echo "STOP server down before batch" >> $G/batch.log; break; }
  out=$(VIRTUAL_ENV= uv run --no-sync python -m glassriver.cli --config $G/cfg/config.yaml extract --endpoint local_qwen36 --limit 4 2>&1)
  echo "$(date +%T) batch $i try $tries ids=$ids: $(echo "$out" | tr -d '\n ' | tail -c 300)" >> $G/batch.log
  echo "$out" | grep -q '"papers":' || { echo "STOP bad output" >> $G/batch.log; break; }
  if echo "$out" | grep -Eq '"errors": [1-9]' && [ $tries -lt 1 ]; then tries=1; continue; fi
  tries=0
  python3 - "$G" $ids <<P
import sqlite3,sys
G=${G:?set G to the scratch gate directory}
for a in sys.argv[2:]: c.execute("update corpus set extracted_at=coalesce(extracted_at,datetime('now')) where arxiv_id=?",(a,))
c.commit()
P
done
echo finished >> $G/batch.log
