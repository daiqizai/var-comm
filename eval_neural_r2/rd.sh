for i in "$@"; do
 (source env.sh $((1+2*(i%2))); "$PY" -u source.py "$i" >runtime/logs/rd$i 2>&1) &
done
wait
