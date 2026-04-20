/* check.m — JIT-compile an MSL file and report. No dispatch.
 *   clang -fobjc-arc -framework Foundation -framework Metal -o check check.m
 *   ./check shader.metal
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: check shader.metal\n"); return 1; }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no device\n"); return 1; }
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) { fprintf(stderr, "read: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:[MTLCompileOptions new] error:&err];
        if (!lib) { fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String); return 2; }
        printf("ok: %s on %s\n", argv[1], dev.name.UTF8String);
        for (NSString *n in lib.functionNames) printf("  fn: %s\n", n.UTF8String);
        return 0;
    }
}
