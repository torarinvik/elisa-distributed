/* What the small C library that a container's programs are linked with lacks: a stopped program would print where it
   was. */
int backtrace(void **frames, int most) { return (void)frames, (void)most, 0; }
void backtrace_symbols_fd(void *const *frames, int count, int file) { (void)frames, (void)count, (void)file; }
