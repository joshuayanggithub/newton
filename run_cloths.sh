#!/bin/bash
scripts=(
  "uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames 2300 --viewer usd --stage-path example_robot_manipulating_cloth_heuristic1.usd --cloth-name rand_0DGH540E96"
  "uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames 2300 --viewer usd --stage-path example_robot_manipulating_cloth_heuristic2.usd --cloth-name rand_05H6WP8PJX"
  "uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames 2300 --viewer usd --stage-path example_robot_manipulating_cloth_heuristic3.usd --cloth-name rand_5HJO6RALMU"
  "uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames 2300 --viewer usd --stage-path example_robot_manipulating_cloth_heuristic4.usd --cloth-name rand_LKC1OG530J"
  "uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames 2300 --viewer usd --stage-path example_robot_manipulating_cloth_heuristic5.usd --cloth-name rand_ZY50R49CHY"
  "uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames 2300 --viewer usd --stage-path example_robot_manipulating_cloth_heuristic6.usd --cloth-name rand_0RB48NAGMQ"
)

mkdir -p logs

for i in "${!scripts[@]}"; do
  ${scripts[$i]} > "logs/job_$((i+1)).out" 2>&1 &
done

wait
echo "All scripts finished."

# Print each log in order, then delete
for i in "${!scripts[@]}"; do
  log="logs/job_$((i+1)).out"
  echo "===== JOB $((i+1)) OUTPUT ====="
  cat "$log"
  rm "$log"
done

echo "All logs printed and deleted."
