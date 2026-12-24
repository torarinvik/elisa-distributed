/* The launcher and the ridge trainer as programs, on every system: what their processes are told, and what happens when
   one fails, is killed or is asked to stop. Every file lies in a folder whose name holds blanks and letters outside
   ASCII. Usage: process_checks LAUNCHER RIDGE_TRAIN RIDGE_LIBRARY
   `process_checks --within OUTPUT COMMAND...` runs a command whose output OUTPUT receives, for two minutes at most.
   `process_checks --loads LIBRARY FUNCTION` tells whether a shared library loads and has a function. */
#include "elisa_ridge.h"
#include "members.h"

#ifdef _WIN32
#include <tlhelp32.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#endif

enum { WIDTH = 256, OUTPUTS = 2, ROWS = 24000, PROCESSES = 3, MACHINES = 3, INTERRUPTED = 130 };

#define ODD_ARGUMENT "two wørds \"quoted\" \\"

static void errors_shown(void);

static char folder[1200], own_program[4096];
static int checks;

#define REQUIRE(condition)                                                     \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);            \
            errors_shown();                                                    \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static void passed(const char *name) {
    printf("ok %d %s\n", ++checks, name);
    fflush(stdout);
}

static void path_of(char *path, const char *name) { snprintf(path, 1400, "%s%s", folder, name); }

/* A program that runs apart from this one's console, and the number the system knows it by. */
typedef struct {
    Member member;
    int number;
} Running;

#ifdef _WIN32

static void own_program_found(const char *unused) {
    wchar_t name[MAX_PATH + 1];
    (void)unused;
    GetModuleFileNameW(NULL, name, MAX_PATH + 1);
    REQUIRE(WideCharToMultiByte(CP_UTF8, 0, name, -1, own_program, sizeof own_program, NULL, NULL) > 0);
}

static void folder_made(void) {
    wchar_t *name = wide(folder);
    REQUIRE(CreateDirectoryW(name, NULL));
    free(name);
}

static void folder_removed(void) {
    wchar_t *name = wide(folder);
    REQUIRE(RemoveDirectoryW(name));
    free(name);
}

/* ARGUMENT between quotes, by the rules of CommandLineToArgvW. */
static void quoted(char *line, const char *argument) {
    char *end = line + strlen(line);
    size_t run = 0;
    *end++ = '"';
    for (; *argument != 0; argument++) {
        if (*argument == '"')
            for (size_t index = 0; index <= run; index++) *end++ = '\\';
        run = *argument == '\\' ? run + 1 : 0;
        *end++ = *argument;
    }
    while (run-- > 0) *end++ = '\\';
    strcpy(end, "\" ");
}

static Running begun(const char *const *arguments, const char *errors) {
    static char line[16384];
    SECURITY_ATTRIBUTES shared = {.nLength = sizeof shared, .bInheritHandle = TRUE};
    PROCESS_INFORMATION made;
    line[0] = 0;
    for (; *arguments != NULL; arguments++) quoted(line, *arguments);
    wchar_t *text = wide(line), *name = wide(errors);
    HANDLE file = CreateFileW(name, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &shared, CREATE_ALWAYS, 0, NULL);
    STARTUPINFOW startup = {.cb = sizeof startup, .dwFlags = STARTF_USESTDHANDLES, .hStdOutput = file, .hStdError = file};
    REQUIRE(file != INVALID_HANDLE_VALUE);
    REQUIRE(CreateProcessW(NULL, text, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &startup, &made));
    CloseHandle(file);
    CloseHandle(made.hThread);
    free(text);
    free(name);
    return (Running){.member = made.hProcess, .number = (int)made.dwProcessId};
}

/* The process that NUMBER starts as its child at PLACE, or 0. */
static int child_of(int number, int place) {
    PROCESSENTRY32W entry = {.dwSize = sizeof entry};
    HANDLE all = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    int found = 0;
    for (BOOL more = Process32FirstW(all, &entry); more && found == 0; more = Process32NextW(all, &entry))
        if ((int)entry.th32ParentProcessID == number && wcscmp(entry.szExeFile, L"conhost.exe") != 0 && place-- == 0)
            found = (int)entry.th32ProcessID;
    CloseHandle(all);
    return found;
}

static void killed(int number) {
    HANDLE process = OpenProcess(PROCESS_TERMINATE, FALSE, (DWORD)number);
    if (process == NULL) return;
    TerminateProcess(process, 1);
    CloseHandle(process);
}

static int gone(int number) {
    HANDLE process = OpenProcess(SYNCHRONIZE, FALSE, (DWORD)number);
    if (process == NULL) return 1;
    int ended = WaitForSingleObject(process, 20000) == WAIT_OBJECT_0;
    CloseHandle(process);
    return ended;
}

/* Press Ctrl-C in the program's own console. This process joins it for the moment, and does not listen. */
static void interrupted(Running program) {
    FreeConsole();
    REQUIRE(AttachConsole((DWORD)program.number));
    SetConsoleCtrlHandler(NULL, TRUE);
    REQUIRE(GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0));
    pause_for(200);
    FreeConsole();
    SetConsoleCtrlHandler(NULL, FALSE);
    AttachConsole(ATTACH_PARENT_PROCESS);
}

/* Whatever this process starts ends with it. */
static void children_bound(void) {
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE};
    HANDLE job = CreateJobObjectW(NULL, NULL);
    REQUIRE(SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof limits));
    REQUIRE(AssignProcessToJobObject(job, GetCurrentProcess()));
}

#else

static void children_bound(void) {}

static void own_program_found(const char *name) { snprintf(own_program, sizeof own_program, "%s", name); }

static void folder_made(void) { REQUIRE(mkdir(folder, 0700) == 0); }

static void folder_removed(void) { REQUIRE(rmdir(folder) == 0); }

static Running begun(const char *const *arguments, const char *errors) {
    pid_t child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        int file = open(errors, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        dup2(file, 1);
        dup2(file, 2);
        execvp(arguments[0], (char *const *)arguments);
        _exit(LOST);
    }
    return (Running){.member = child, .number = (int)child};
}

static int child_of(int number, int place) {
    char command[64], line[64];
    int found = 0;
    snprintf(command, sizeof command, "pgrep -P %d", number);
    FILE *listed = popen(command, "r");
    REQUIRE(listed != NULL);
    while (fgets(line, sizeof line, listed) != NULL)
        if (place-- == 0) found = atoi(line);
    pclose(listed);
    return found;
}

static void killed(int number) { kill(number, SIGKILL); }

static int gone_within(int number, int milliseconds) {
    for (int waited = 0; waited <= milliseconds; waited += 10) {
        if (kill(number, 0) != 0 && errno == ESRCH) return 1;
        pause_for(10);
    }
    return 0;
}

static int gone(int number) { return gone_within(number, 20000); }

/* The rank of the trainer's worker NUMBER and the port at which it meets the others, from its arguments. */
static int seated(int number, int *rank, int *port) {
    char command[64], line[8192] = "";
    snprintf(command, sizeof command, "ps -ww -o args= -p %d", number);
    FILE *listed = popen(command, "r");
    REQUIRE(listed != NULL);
    int read = fgets(line, sizeof line, listed) != NULL;
    pclose(listed);
    const char *place = strstr(line, "--worker ");
    return read && place != NULL && sscanf(place, "--worker %d %*d %d", rank, port) == 2;
}

/* Stop all workers of the trainer NUMBER at once, before they meet, and tell which they are, by rank, and the path at which
   they will. A crowded machine may be too late for that. */
static int stopped_before_meeting(int number, int *workers, char *meeting, size_t room) {
    char command[64], line[64];
    int found[PROCESSES] = {0}, count = 0, known = 0, port = 0;
    snprintf(command, sizeof command, "pgrep -P %d", number);
    FILE *listed = popen(command, "r");
    REQUIRE(listed != NULL);
    while (count < PROCESSES && fgets(line, sizeof line, listed) != NULL)
        if (kill(atoi(line), SIGSTOP) == 0) found[count++] = atoi(line);
    pclose(listed);
    for (int index = 0; index < count; index++) {
        int rank = 0;
        if (!seated(found[index], &rank, &port) || rank < 0 || rank >= PROCESSES) continue;
        workers[rank] = found[index];
        known++;
    }
    snprintf(meeting, room, "/tmp/elisa-ridge-%d-star", port);
    if (known == PROCESSES && access(meeting, F_OK) != 0) return 1;
    for (int index = 0; index < count; index++) killed(found[index]);
    return 0;
}

/* A worker that waits for others who never come ends soon after the command that started it was killed. */
static void lonely_worker_checked(const char *const *training, const char *errors) {
    Running running = {0};
    int workers[PROCESSES] = {0}, caught = 0, waits = 0;
    char meeting[64];
    for (int tries = 0; tries < 200 && !caught; tries++) {
        running = begun(training, errors);
        pause_for(5 + tries % 40);
        caught = stopped_before_meeting(running.number, workers, meeting, sizeof meeting);
        if (caught) break;
        killed(running.number);
        status_of(running.member);
    }
    REQUIRE(caught);
    kill(workers[0], SIGCONT);
    for (int looks = 0; looks < 6000 && !waits; looks++) {
        waits = access(meeting, F_OK) == 0;
        pause_for(10);
    }
    killed(running.number);
    status_of(running.member);
    int ended = gone(workers[0]);
    for (int rank = 0; rank < PROCESSES; rank++) killed(workers[rank]);
    REQUIRE(waits);
    REQUIRE(ended);
    REQUIRE(gone(workers[1]) && gone(workers[2]));
    passed("a worker that waits for the others ends with the command");
}

static void interrupted(Running program) { kill(program.number, SIGINT); }

#endif

static size_t contents(const char *name, char *bytes, size_t room) {
    char path[1400];
    path_of(path, name);
    FILE *file = file_opened(path, "rb");
    if (file == NULL) return 0;
    size_t count = fread(bytes, 1, room - 1, file);
    fclose(file);
    bytes[count] = 0;
    return count;
}

static void removed(const char *name) {
    char path[1400];
    path_of(path, name);
    file_removed(path);
}

static int told(const char *part) {
    static char text[65536];
    contents("errors", text, sizeof text);
    return strstr(text, part) != NULL;
}

/* What the program that failed a check had to say. */
static void errors_shown(void) {
    static char text[4096];
    contents("errors", text, sizeof text);
    fprintf(stderr, "%s", text);
}

static int run(const char *const *arguments) {
    char errors[1400];
    path_of(errors, "errors");
    return status_of(begun(arguments, errors).member);
}

/* What a process that the launcher started does: say its place and its number, and then what HOW says. */
static int child(const char *how, const char *path) {
    char name[1500];
    const char *rank = getenv("RANK"), *size = getenv("WORLD_SIZE"), *device = getenv("ELISA_DEVICE"), *port = getenv("MASTER_PORT");
    if (rank == NULL || size == NULL || port == NULL) return 9;
    snprintf(name, sizeof name, "%splace-%s", path, rank);
    FILE *file = file_opened(name, "wb");
    if (file == NULL) return 10;
    fprintf(file, "%d of %s on %s", number_of_this_process(), size, device == NULL ? "none" : device);
    if (fclose(file) != 0) return 11;
    if (strcmp(how, "end") == 0) return atoi(port) == 0;
    if (strcmp(how, "fail") == 0 && rank[0] == '0') {
        /* Not before the other has told its place, by which the check finds it. */
        char text[128];
        snprintf(folder, sizeof folder, "%s", path);
        for (int looks = 0; looks < 3000 && (contents("place-1", text, sizeof text) == 0 || strstr(text, " on ") == NULL); looks++)
            pause_for(10);
        return 3;
    }
    pause_for(600000);
    return 0;
}

/* The number of the process of RANK, once it has said it, and what else it said. */
static int placed(int rank, char *said) {
    char name[32], text[128];
    snprintf(name, sizeof name, "place-%d", rank);
    for (int tries = 0; tries < 1000; tries++) {
        if (contents(name, text, sizeof text) > 0 && strstr(text, " on ") != NULL) {
            char *rest = NULL;
            int number = (int)strtol(text, &rest, 10);
            if (said != NULL) strcpy(said, rest);
            removed(name);
            return number;
        }
        pause_for(10);
    }
    fprintf(stderr, "rank %d said nothing\n", rank);
    exit(1);
}

static void launcher_checked(const char *launcher) {
    const char *placing[] = {launcher, "--processes", "3", "--devices", "cpu, metal", own_program, "--child", "end", folder, ODD_ARGUMENT, "", NULL};
    REQUIRE(run(placing) == 0);
    char said[128];
    const char *devices[] = {" of 3 on cpu", " of 3 on metal", " of 3 on cpu"};
    for (int rank = 0; rank < 3; rank++) {
        placed(rank, said);
        REQUIRE(strcmp(said, devices[rank]) == 0);
    }
    passed("each process learns its place, and receives its arguments whole");

    const char *failing[] = {launcher, "--processes=2", own_program, "--child", "fail", folder, ODD_ARGUMENT, "", NULL};
    REQUIRE(run(failing) == 3 && told("rank 0 exited with status 3"));
    placed(0, NULL);
    REQUIRE(gone(placed(1, NULL)));
    passed("a failure stops the others and gives its status");

    const char *missing[] = {launcher, "--processes", "2", "elisa-no-such-program", NULL};
    REQUIRE(run(missing) == 127);
    const char *wrong[] = {launcher, "--processes", "0", own_program, NULL};
    REQUIRE(run(wrong) == 2 && told("usage:"));
    passed("a missing program and wrong options are refused");

    const char *waiting[] = {launcher, "--processes", "2", own_program, "--child", "wait", folder, ODD_ARGUMENT, "", NULL};
    char errors[1400];
    path_of(errors, "errors");
    Running running = begun(waiting, errors);
    int first = placed(0, NULL), second = placed(1, NULL);
    interrupted(running);
    REQUIRE(status_of(running.member) == INTERRUPTED);
    REQUIRE(gone(first) && gone(second));
    passed("an interrupt stops the launcher and its processes");

#ifdef _WIN32
    running = begun(waiting, errors);
    first = placed(0, NULL), second = placed(1, NULL);
    killed(running.number);
    status_of(running.member);
    REQUIRE(gone(first) && gone(second));
    passed("the processes end with a launcher that is killed");
#endif
}

static void rows_written(const char *path) {
    static double row[WIDTH + OUTPUTS];
    uint64_t shape[] = {WIDTH, OUTPUTS, ROWS};
    FILE *file = file_opened(path, "wb");
    REQUIRE(file != NULL && fwrite("ELROWS01", 1, 8, file) == 8 && fwrite(shape, 8, 3, file) == 3);
    for (uint64_t index = 0; index < ROWS; index++) {
        for (uint64_t column = 0; column < WIDTH + OUTPUTS; column++)
            row[column] = (double)((column * column * 7 + 3 * column + index % 503 * 31) % 1009) / 512.0 - 1.0;
        REQUIRE(fwrite(row, sizeof *row, WIDTH + OUTPUTS, file) == WIDTH + OUTPUTS);
    }
    REQUIRE(fclose(file) == 0);
}

static int alike(const char *one, const char *other) {
    enum { ROOM = 1 << 21 };
    char *left = malloc(ROOM), *right = malloc(ROOM);
    REQUIRE(left != NULL && right != NULL);
    size_t count = contents(one, left, ROOM);
    int same = count > 0 && count < ROOM - 1 && contents(other, right, ROOM) == count && memcmp(left, right, count) == 0;
    free(left);
    free(right);
    return same;
}

/* Three trainers that meet at 127.0.0.1 as machines would, each with a checkpoint of its own, of which rank 0 writes its. */
static void machines_checked(const char *trainer, const char *rows, const char *whole) {
    char checkpoints[MACHINES][1400], errors[MACHINES][1400], ranks[MACHINES][2] = {"0", "1", "2"}, port[8];
    Running running[MACHINES];
    snprintf(port, sizeof port, "%u", (unsigned)test_port(200));
    for (int rank = 0; rank < MACHINES; rank++) {
        char name[32];
        snprintf(name, sizeof name, "machine-%d", rank);
        path_of(checkpoints[rank], name);
        snprintf(name, sizeof name, "machine-errors-%d", rank);
        path_of(errors[rank], name);
        const char *training[] = {trainer, rows, checkpoints[rank], "--penalty", "0.5", "--save-every", "1024", "--machines", "3", "--rank",
                                  ranks[rank], "--address", "127.0.0.1", "--port", port, "--timeout", "20", NULL};
        running[rank] = begun(training, errors[rank]);
    }
    for (int rank = 0; rank < MACHINES; rank++) REQUIRE(status_of(running[rank].member) == 0);
    REQUIRE(alike("machine-0", whole));
    file_removed(checkpoints[0]);
    for (int rank = 0; rank < MACHINES; rank++) file_removed(errors[rank]);
}

/* Whether rank 0 of the trainers has kept a part of its work for CHECKPOINT. */
static int part_kept(const char *checkpoint) {
    char name[128], byte[2];
    ridge_part(name, sizeof name, checkpoint, PROCESSES, WIDTH, OUTPUTS, ROWS, 0.5);
    return contents(name, byte, sizeof byte) > 0;
}

/* How often the trainer has said that it lost a process. */
static int losses(void) {
    static char text[65536];
    int count = 0;
    if (contents("errors", text, sizeof text) == 0) return 0;
    for (const char *place = text; (place = strstr(place, "a process was lost")) != NULL; place++) count++;
    return count;
}

/* Let some time pass before the next look at what a check waits for. After half a minute of looks, say what that was. */
static void look_again(int looks, const char *awaited) {
    if (looks == 6000) {
        fprintf(stderr, "waited in vain for %s\n", awaited);
        errors_shown();
        exit(1);
    }
    pause_for(5);
}

/* Fit CHECKPOINT anew, and kill one worker once a part of the work is kept, and another once all have started again.
   Whether both were lost: a fit may end sooner than that. */
static int fitted_with_losses(const char *const *training, const char *errors, const char *checkpoint) {
    char byte[2];
    int worker = 0;
    removed(checkpoint);
    Running running = begun(training, errors);
    for (int looks = 0; !part_kept(checkpoint) && contents(checkpoint, byte, sizeof byte) == 0; looks++)
        look_again(looks, "the trainer to keep a part of its work");
    if ((worker = child_of(running.number, 0)) != 0) killed(worker);
    for (int looks = 0; losses() == 0 && contents(checkpoint, byte, sizeof byte) == 0; looks++)
        look_again(looks, "the trainer to say that it lost a process");
    worker = 0;
    for (int looks = 0; worker == 0 && losses() == 1 && contents(checkpoint, byte, sizeof byte) == 0; looks++)
        if ((worker = child_of(running.number, 0)) == 0) look_again(looks, "the trainer to start its workers again");
    if (worker != 0) killed(worker);
    REQUIRE(status_of(running.member) == 0);
    return losses() == 2;
}

static void trainer_checked(const char *trainer, const char *library) {
    char rows[1400], whole[1400], lossy[1400], again[1400], errors[1400];
    path_of(rows, "rows ✓");
    path_of(whole, "whole");
    path_of(lossy, "løssy");
    path_of(again, "again");
    path_of(errors, "errors");
    rows_written(rows);
    const char *training[] = {trainer, rows, whole, "--penalty", "0.5", "--processes", "3", "--save-every", "1024", "--retries", "9", NULL, NULL};
    REQUIRE(run(training) == 0);
    REQUIRE(run(training) == 0 && !told("lost"));
    passed("a fit replaces its checkpoint");

    training[2] = lossy;
    int two_killed = 0;
    for (int tries = 0; tries < 20 && !two_killed; tries++) two_killed = fitted_with_losses(training, errors, "løssy");
    REQUIRE(two_killed && "two workers killed during one of twenty fits");
    REQUIRE(alike("løssy", "whole"));
    passed("killed workers do not change a byte");

    Running running;
    training[2] = again;
#ifndef _WIN32
    lonely_worker_checked(training, errors);
#endif
    /* Killed once the first worker has kept a part of its work. A fit that ends sooner than that is started again. */
    int interrupted_midway = 0;
    for (int tries = 0; tries < 20 && !interrupted_midway; tries++) {
        removed("again");
        running = begun(training, errors);
        char byte[2];
        for (int looks = 0; looks < 6000 && !part_kept("again") && contents("again", byte, sizeof byte) == 0; looks++) pause_for(5);
        int worker = child_of(running.number, 0);
        killed(running.number);
        status_of(running.member);
        REQUIRE(worker == 0 || gone(worker));
        interrupted_midway = worker != 0 && contents("again", byte, sizeof byte) == 0;
    }
    REQUIRE(interrupted_midway);
    training[11] = "--resume";
    REQUIRE(run(training) == 0 && alike("again", "whole"));
    passed("an interrupted fit leaves no process and resumes");

    static char secret[] = "ELISA_GROUP_SECRET=known to three trainers", nothing[] = "ELISA_GROUP_SECRET=";
    machines_checked(trainer, rows, "whole");
    REQUIRE(putenv(secret) == 0);
    machines_checked(trainer, rows, "whole");
    REQUIRE(putenv(nothing) == 0);
    passed("trainers that meet over TCP learn as one, with and without a secret");

    /* The library finds the program beside itself, and hears why it refused its work. */
    int32_t (*train)(const ElisaRidgeJob *, uint32_t *, const uint32_t *) =
        (int32_t (*)(const ElisaRidgeJob *, uint32_t *, const uint32_t *))function_of(library, "elisa_ridge_train");
    uint32_t lost = 9;
    ElisaRidgeJob job = {.rows = rows, .checkpoint = again, .penalty = -1, .save_every = 1024, .processes = PROCESSES, .timeout = 20};
    REQUIRE(train != NULL && train(&job, &lost, NULL) == 66);
    job.penalty = 0.5;
    file_removed(again);
    REQUIRE(train(&job, &lost, NULL) == 0 && lost == 0 && alike("again", "whole"));
    passed("the shared library trains as the program does");

    training[1] = whole;
    REQUIRE(run(training) == 1 && told("not a rows file"));
    passed("a file that holds no rows is refused");
    file_removed(rows);
    file_removed(whole);
    file_removed(lossy);
    file_removed(again);
}

/* Whether the last two arguments arrived as they were sent. Windows' C runtime hands `main` other bytes for some letters. */
static int received(int count, char **arguments) {
#ifdef _WIN32
    wchar_t *expected = wide(ODD_ARGUMENT);
    int argument_count = 0;
    wchar_t **given = CommandLineToArgvW(GetCommandLineW(), &argument_count);
    (void)arguments;
    return given != NULL && argument_count == count && wcscmp(given[count - 2], expected) == 0 && given[count - 1][0] == 0;
#else
    return strcmp(arguments[count - 2], ODD_ARGUMENT) == 0 && arguments[count - 1][0] == 0;
#endif
}

int main(int count, char **arguments) {
    char base[1024];
    temporary_folder(base, sizeof base);
    if (count == 6 && strcmp(arguments[1], "--child") == 0) {
        char *path = arguments[3];
#ifdef _WIN32
        int argument_count = 0;
        wchar_t **given = CommandLineToArgvW(GetCommandLineW(), &argument_count);
        path = malloc(4096);
        if (given == NULL || path == NULL || WideCharToMultiByte(CP_UTF8, 0, given[3], -1, path, 4096, NULL, NULL) == 0) return 12;
#endif
        return received(count, arguments) ? child(arguments[2], path) : 8;
    }
    if (count > 3 && strcmp(arguments[1], "--within") == 0) {
        children_bound();
        return status_of(begun((const char *const *)arguments + 3, arguments[2]).member);
    }
    if (count == 4 && strcmp(arguments[1], "--loads") == 0) return function_of(arguments[2], arguments[3]) == 0;
    if (count != 4) return 2;
    own_program_found(arguments[0]);
    snprintf(folder, sizeof folder, "%selisa prøve ✓ %d/", base, number_of_this_process());
    folder_made();
    launcher_checked(arguments[1]);
    trainer_checked(arguments[2], arguments[3]);
    removed("errors");
    folder_removed();
    return 0;
}
