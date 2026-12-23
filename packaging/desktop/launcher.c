// Native bundle entry point for Developer ID signing. Keep the environment isolated.
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    char binary[PATH_MAX], path[PATH_MAX], python[PATH_MAX], launch[PATH_MAX];
    uint32_t size = sizeof(binary);
    if (_NSGetExecutablePath(binary, &size) || !realpath(binary, path)) return 1;
    char *last = strrchr(path, '/');
    if (!last) return 1;
    *last = 0;
    if (snprintf(python, sizeof python, "%s/../Resources/runtime/bin/python3", path) >= PATH_MAX ||
        snprintf(launch, sizeof launch, "%s/../Resources/launch.py", path) >= PATH_MAX) return 1;
    char **args = calloc((size_t)argc + 4, sizeof(char *));
    if (!args) return 1;
    args[0] = python;
    args[1] = "-I";
    args[2] = "-B";
    args[3] = launch;
    for (int i = 1; i < argc; ++i) args[i + 3] = argv[i];
    execv(python, args);
    perror("AI Image Processor");
    return 1;
}
