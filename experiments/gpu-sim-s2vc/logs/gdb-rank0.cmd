
set pagination off
set confirm off
set breakpoint pending on
set $n = 0
break dlopen
commands
silent
set $n = $n + 1
if $n <= 60
printf "GDBDLOPEN %d %s\n", $n, $rdi
end
continue
end
break cuDeviceGetAttribute
commands
silent
printf "GDBATTR attr=%d dev=%d\n", $rsi, $rdx
info symbol $pc
bt 3
continue
end
run
