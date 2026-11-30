#!/usr/bin/env bash
# List colab CLI / queue runner processes (pid + command), for debugging the overnight queue.
ps -eo pid,etime,args | grep -E "[c]olab|[q]ueue_runner" | cut -c1-150
