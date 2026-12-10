# The start.sh banner: QWEN4 in block letters, with MIA AI LAB under it. Sourced by start.sh, which sets M, D and R.
banner() {
  local m=${M:-} d=${D:-} r=${R:-}
  printf '%s' "$m"
  cat <<'ART'
   ██████╗ ██╗    ██╗███████╗███╗   ██╗██╗  ██╗
  ██╔═══██╗██║    ██║██╔════╝████╗  ██║██║  ██║
  ██║   ██║██║ █╗ ██║█████╗  ██╔██╗ ██║███████║
  ██║▄▄ ██║██║███╗██║██╔══╝  ██║╚██╗██║╚════██║
  ╚██████╔╝╚███╔███╔╝███████╗██║ ╚████║     ██║
   ╚══▀▀═╝  ╚══╝╚══╝ ╚══════╝╚═╝  ╚═══╝     ╚═╝
ART
  printf '%s  35B-A3B-FP8 · 1M context · 1207 MTP · TensorFold · one DGX Spark%s\n' "$d" "$r"
  printf '%s  M I A   A I   L A B%s\n' "$m" "$r"
}
