#!/bin/bash
# Recalcula e plota omegab (banhos independentes) na ordem lento -> intermediario -> rapido.
# Backup dos dados antigos em <regime>/data/backup_2026-12-01/ (parcial movido, npz copiado).
B=/home/pablomesq/python-projetos/brode/2foton-Nsitio-termico/infidelidade_N/omegab
L=$B/logs_2026-12-01
PROCS=8
export PYTHONUNBUFFERED=1
backup() {  # $1 = pasta do regime, $2 = nome do regime
  mkdir -p "$1/data/backup_2026-12-01"
  [ -f "$1/data/parcial_grade_$2_nbar0.npz" ] && mv "$1/data/parcial_grade_$2_nbar0.npz" "$1/data/backup_2026-12-01/"
  [ -f "$1/data/inf_N_$2_nbar0.npz" ] && cp -p "$1/data/inf_N_$2_nbar0.npz" "$1/data/backup_2026-12-01/"
}
etapa() {  # $1 pasta, $2 regime, $3 script calc, $4 script plot
  echo "=== $(date '+%F %T') inicio $2" >> $L/status.txt
  backup "$1" "$2"
  cd "$1" || exit 1
  if python3 "$3" --procs $PROCS > $L/calc_$2.log 2>&1; then
     echo "    $(date '+%F %T') calculo $2 ok" >> $L/status.txt
  else
     echo "    $(date '+%F %T') calculo $2 FALHOU (ver calc_$2.log)" >> $L/status.txt; return
  fi
  if python3 "$4" > $L/plot_$2.log 2>&1; then
     echo "    $(date '+%F %T') plot $2 ok" >> $L/status.txt
  else
     echo "    $(date '+%F %T') plot $2 FALHOU (ver plot_$2.log)" >> $L/status.txt
  fi
}
etapa $B/lento   lento         $B/lento/calcular_lento.py      $B/lento/plotar_omegab.py
etapa $B/interme intermediario $B/calcular_intermediario.py    $B/plotar_intermediario.py
etapa $B/rapido  rapido        $B/calcular_rapido.py           $B/plotar_rapido.py
echo "=== $(date '+%F %T') FIM" >> $L/status.txt
