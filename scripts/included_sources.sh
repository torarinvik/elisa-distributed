#!/bin/sh
# Prints an Elisa source file and every file that it includes, directly or through others, each once.
# Files of the standard library are left out, as the compiler's stamp stands for them.
# An include is looked for beside the file that has it, then in each FOLDER, as the compiler's -I does. One that is
# nowhere is printed with the last folder, so that the compiler names it when it needs it.
# With --contents each file's text follows its name.
# usage: scripts/included_sources.sh [--contents] FILE [FOLDER...]
contents=0
if [ "$1" = --contents ]; then contents=1; shift; fi
exec awk -v contents="$contents" '
# A path without "." and "folder/.." in it.
function plain(path,    parts, kept, count, place, depth) {
    count = split(path, parts, "/")
    depth = 0
    for (place = 1; place <= count; place++)
        if (parts[place] == ".." && depth > 0 && kept[depth] != "..") depth--
        else if (parts[place] != ".") kept[++depth] = parts[place]
    path = kept[1]
    for (place = 2; place <= depth; place++) path = path "/" kept[place]
    return path
}
function is_there(path,    line, status) {
    status = (getline line < path)
    close(path)
    return status >= 0
}
# Where the file is that FOLDER/file includes as NAME.
function found(folder, name,    path, place) {
    path = plain(folder name)
    for (place = 2; place < ARGC && !is_there(path); place++) path = plain(ARGV[place] "/" name)
    return path
}
BEGIN {
    files[1] = ARGV[1]
    known[files[1]] = 1
    last = 1
    for (current = 1; current <= last; current++) {
        file = files[current]
        folder = file
        if (!sub(/\/[^\/]*$/, "/", folder)) folder = ""
        print file
        while ((status = (getline line < file)) > 0) {
            if (contents) print line
            if (line !~ /^[ \t]*include[ \t]+"/) continue
            split(line, quoted, "\"")
            if (quoted[2] ~ /^std:/) continue
            path = found(folder, quoted[2])
            if (!(path in known)) { known[path] = 1; files[++last] = path }
        }
        close(file)
    }
}' "$@"
