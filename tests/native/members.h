/* What the C tests ask of the system, alike on POSIX and on Windows: members of a group as processes that start this
   program anew with their rank and port, threads, pauses and temporary files. Paths are UTF-8, as the libraries take them. */
#ifndef ELISA_TEST_MEMBERS_H
#define ELISA_TEST_MEMBERS_H

#ifdef _WIN32
#include <winsock2.h>
#include <windows.h>
#else
#include <dlfcn.h>
#include <signal.h>
#include <sys/wait.h>
#endif
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* The exit status of a process that did not end in time, was killed, or could not be asked. */
enum { LOST = 255, MEMBER_SECONDS = 120 };

#ifdef _WIN32

typedef HANDLE Member;

static wchar_t *wide(const char *text) {
    int size = MultiByteToWideChar(CP_UTF8, 0, text, -1, NULL, 0);
    wchar_t *result = calloc((size_t)size, sizeof *result);
    if (result == NULL) _exit(1);
    MultiByteToWideChar(CP_UTF8, 0, text, -1, result, size);
    return result;
}

static inline int number_of_this_process(void) { return (int)GetCurrentProcessId(); }

static inline void ended_at_once(void) { TerminateProcess(GetCurrentProcess(), LOST); }

static inline void pause_for(unsigned milliseconds) { Sleep(milliseconds); }

/* The folder for temporary files, with a separator at its end. */
static inline void temporary_folder(char *folder, size_t size) {
    wchar_t name[MAX_PATH + 1];
    GetTempPathW(MAX_PATH + 1, name);
    if (WideCharToMultiByte(CP_UTF8, 0, name, -1, folder, (int)size, NULL, NULL) == 0) _exit(1);
}

static inline FILE *file_opened(const char *path, const char *mode) {
    wchar_t *name = wide(path), *how = wide(mode);
    FILE *file = _wfopen(name, how);
    free(name);
    free(how);
    return file;
}

static inline void file_removed(const char *path) {
    wchar_t *name = wide(path);
    _wunlink(name);
    free(name);
}

/* Start this program again with ARGUMENTS, none of which holds a blank or a quote. */
static inline int started(Member *member, const char *arguments) {
    wchar_t program[MAX_PATH + 1], line[2 * MAX_PATH], *given = wide(arguments);
    STARTUPINFOW startup = {.cb = sizeof startup};
    PROCESS_INFORMATION made;
    GetModuleFileNameW(NULL, program, MAX_PATH + 1);
    _snwprintf(line, 2 * MAX_PATH, L"\"%ls\" %ls", program, given);
    free(given);
    if (!CreateProcessW(program, line, NULL, NULL, TRUE, 0, NULL, NULL, &startup, &made)) return 0;
    CloseHandle(made.hThread);
    *member = made.hProcess;
    return 1;
}

static inline int status_of(Member member) {
    DWORD status = LOST;
    if (WaitForSingleObject(member, MEMBER_SECONDS * 1000) != WAIT_OBJECT_0) {
        fprintf(stderr, "a member did not end in time\n");
        TerminateProcess(member, LOST);
        WaitForSingleObject(member, 5000);
    } else if (!GetExitCodeProcess(member, &status)) {
        status = LOST;
    }
    CloseHandle(member);
    return (int)status;
}

/* The address of FUNCTION in the shared library at PATH, or 0. */
static inline uintptr_t function_of(const char *path, const char *function) {
    wchar_t *name = wide(path);
    HMODULE library = LoadLibraryW(name);
    free(name);
    return library == NULL ? 0 : (uintptr_t)GetProcAddress(library, function);
}

#else

typedef pid_t Member;

static inline int number_of_this_process(void) { return (int)getpid(); }

static inline void ended_at_once(void) { kill(getpid(), SIGKILL); }

static inline void pause_for(unsigned milliseconds) { usleep(milliseconds * 1000); }

static inline void temporary_folder(char *folder, size_t size) { snprintf(folder, size, "/tmp/"); }

static inline FILE *file_opened(const char *path, const char *mode) { return fopen(path, mode); }

static inline void file_removed(const char *path) { unlink(path); }

static const char *this_program;

static inline int started(Member *member, const char *arguments) {
    *member = fork();
    if (*member == 0) {
        char text[512], *table[16] = {(char *)this_program}, *rest = NULL;
        int count = 1;
        snprintf(text, sizeof text, "%s", arguments);
        for (char *word = strtok_r(text, " ", &rest); word != NULL && count < 15; word = strtok_r(NULL, " ", &rest)) table[count++] = word;
        execvp(this_program, table);
        _exit(LOST);
    }
    return *member > 0;
}

static inline int status_of(Member member) {
    int status = 0;
    for (int waited = 0; waited < MEMBER_SECONDS * 100; waited++) {
        pid_t found = waitpid(member, &status, WNOHANG);
        if (found == member) return WIFEXITED(status) ? WEXITSTATUS(status) : LOST;
        if (found < 0) return LOST;
        pause_for(10);
    }
    fprintf(stderr, "a member did not end in time\n");
    kill(member, SIGKILL);
    waitpid(member, &status, 0);
    return LOST;
}

static inline uintptr_t function_of(const char *path, const char *function) {
    void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    return library == NULL ? 0 : (uintptr_t)dlsym(library, function);
}

#endif

/* The start of the paths of what the members of the group at PORT share. */
static inline void shared_prefix(char *prefix, size_t size, const char *name, unsigned port) {
    char folder[1024];
    temporary_folder(folder, sizeof folder);
    snprintf(prefix, size, "%selisa-%s-%u", folder, name, port);
}

/* A port that other runs of the tests are unlikely to use now. */
static inline uint16_t test_port(int place) { return (uint16_t)(20000 + (number_of_this_process() + place) % 12000); }

/* Start SIZE members as `PROGRAM RANK PORT REST`. Counts those that did not end with status 0; LOST_RANK, where it is
   not negative, must be lost instead. */
static inline int failed_members(int size, unsigned port, const char *rest, int lost_rank) {
    Member members[16];
    int begun = 0, failed = 0;
    for (; begun < size; begun++) {
        char arguments[256];
        snprintf(arguments, sizeof arguments, "%d %u %s", begun, port, rest);
        if (!started(&members[begun], arguments)) {
            failed++;
            break;
        }
    }
    for (int rank = 0; rank < begun; rank++) {
        int status = status_of(members[rank]);
        if (status != (rank == lost_rank ? LOST : 0)) {
            fprintf(stderr, "rank %d ended with status %d\n", rank, status);
            failed++;
        }
    }
    return failed;
}

/* The name of the part of its work that rank 0 of PROCESSES ridge trainers keeps for CHECKPOINT, which says what it is a
   part of. */
static inline void ridge_part(char *name, size_t size, const char *checkpoint, int processes, int width, int outputs, int rows,
                              double penalty) {
    uint64_t bits;
    memcpy(&bits, &penalty, sizeof bits);
    snprintf(name, size, "%s.part-0-%d-%d-%d-%d-%llu", checkpoint, processes, width, outputs, rows, (unsigned long long)bits);
}

#endif
