/* What a running program was started with, on macOS and Linux. */
#ifndef ELISA_TESTS_ARGUMENTS_H
#define ELISA_TESTS_ARGUMENTS_H

#include <stdio.h>
#include <string.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

/* The words after the name of the program that runs as NUMBER, with a space between them; 0 if it has ended. The system is
   asked directly, because `ps` may not be started where scripts/without_python.sh of the core holds a program. */
static int arguments_of(int number, char *line, size_t room) {
    static char block[1 << 20];
    size_t length = 0, start = 0;
#ifdef __APPLE__
    int query[] = {CTL_KERN, KERN_PROCARGS2, number}, words = 0;
    length = sizeof block;
    if (sysctl(query, 3, block, &length, NULL, 0) != 0 || length <= sizeof words) return 0;
    memcpy(&words, block, sizeof words);
    start = sizeof words;
    while (start < length && block[start] != 0) start++; /* the program's path, then its padding */
    while (start < length && block[start] == 0) start++;
    size_t end = start;
    for (int word = 0; word < words && end < length; end++) word += block[end] == 0;
    length = end;
#else
    char path[64];
    snprintf(path, sizeof path, "/proc/%d/cmdline", number);
    FILE *file = fopen(path, "r");
    if (file == NULL) return 0;
    length = fread(block, 1, sizeof block, file);
    fclose(file);
#endif
    size_t count = length - start < room - 1 ? length - start : room - 1;
    for (size_t place = 0; place < count; place++) line[place] = block[start + place] == 0 ? ' ' : block[start + place];
    line[count] = 0;
    return count > 0;
}

#endif
