/* Phase 1: Zero-copy IOSurface FP16 ANE architecture microbenchmark. */
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <IOSurface/IOSurface.h>
#include <stdio.h>
#include <sys/time.h>

static double now_ms(void) {
    struct timeval tv; gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e3 + tv.tv_usec * 1e-3;
}

static void bench_one(NSString *path, int B, int C, int W, int iters) {
    @autoreleasepool {
        NSURL *url = [NSURL fileURLWithPath:path];
        MLModelConfiguration *cfg = [MLModelConfiguration new];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;

        double t0 = now_ms();
        NSError *err = nil;
        MLModel *model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
        double load_ms = now_ms() - t0;
        if (!model) {
            printf("FAIL %s: %s\n", path.lastPathComponent.UTF8String, err.localizedDescription.UTF8String);
            return;
        }

        __block NSString *devStr = @"unknown";
        if (@available(macOS 14.4, *)) {
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [MLComputePlan loadContentsOfURL:url configuration:cfg completionHandler:^(MLComputePlan *plan, NSError *perr) {
                if (plan && !perr && plan.modelStructure.program) {
                    int ane = 0, gpu = 0, cpu = 0;
                    MLModelStructureProgramFunction *fn = plan.modelStructure.program.functions[@"main"];
                    for (MLModelStructureProgramOperation *op in fn.block.operations) {
                        MLComputePlanDeviceUsage *du = [plan computeDeviceUsageForMLProgramOperation:op];
                        if ([du.preferredComputeDevice isKindOfClass:[MLNeuralEngineComputeDevice class]]) ane++;
                        else if ([du.preferredComputeDevice isKindOfClass:[MLGPUComputeDevice class]]) gpu++;
                        else if ([du.preferredComputeDevice isKindOfClass:[MLCPUComputeDevice class]]) cpu++;
                    }
                    devStr = [NSString stringWithFormat:@"ANE=%2d GPU=%d CPU=%d", ane, gpu, cpu];
                }
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC));
        }

        /* Allocate FP16 MLMultiArray (zero-copy friendly contiguous FP16) */
        MLMultiArray *arr = [[MLMultiArray alloc] initWithShape:@[@(B), @(C), @1, @(W)]
                                                       dataType:MLMultiArrayDataTypeFloat16 error:&err];
        uint16_t *p = (uint16_t *)arr.dataPointer;
        NSInteger n = (NSInteger)B * C * W;
        for (NSInteger i = 0; i < n; i++) p[i] = 0x3800; /* 0.5 in fp16 */
        id<MLFeatureProvider> inp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": arr} error:&err];

        /* Warmup */
        for (int w = 0; w < 8; w++) {
            id<MLFeatureProvider> out = [model predictionFromFeatures:inp error:&err];
            if (!out) { printf("PRED ERR %s: %s\n", path.lastPathComponent.UTF8String, err.localizedDescription.UTF8String); return; }
        }

        double b0 = now_ms();
        for (int i = 0; i < iters; i++) {
            @autoreleasepool {
                [model predictionFromFeatures:inp error:&err];
            }
        }
        double ms = (now_ms() - b0) / iters;
        double tps = (double)(B * W) / (ms * 1e-3);
        printf("%-26s | load=%5.0fms | lat=%6.3fms | %8.0f tok/s (%4.2fM) | %s\n",
               path.lastPathComponent.UTF8String, load_ms, ms, tps, tps / 1e6, devStr.UTF8String);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    NSString *dir = [NSString stringWithUTF8String:argv[1]];
    struct { const char *name; int B, C, W, iters; } cases[] = {
        { "conv2l_c192_b1_w256.mlmodelc",    1, 192, 256, 200 },
        { "hybrid2l_c192_b1_w256.mlmodelc",  1, 192, 256, 200 },
        { "attn2l_c192_b1_w256.mlmodelc",    1, 192, 256, 200 },
        { "conv2l_c192_b16_w256.mlmodelc",  16, 192, 256,  60 },
        { "hybrid2l_c192_b16_w256.mlmodelc",16, 192, 256,  60 },
        { "attn2l_c192_b16_w256.mlmodelc",  16, 192, 256,  60 },
        { "conv2l_c256_b16_w256.mlmodelc",  16, 256, 256,  60 },
        { "hybrid2l_c256_b16_w256.mlmodelc",16, 256, 256,  60 },
        { "attn2l_c256_b16_w256.mlmodelc",  16, 256, 256,  60 },
    };
    printf("=== Phase 1: M4 Max ANE Screener Architecture Benchmark (FP16 I/O) ===\n");
    for (int i = 0; i < 9; i++) {
        NSString *p = [dir stringByAppendingPathComponent:[NSString stringWithUTF8String:cases[i].name]];
        bench_one(p, cases[i].B, cases[i].C, cases[i].W, cases[i].iters);
    }
    return 0;
}
