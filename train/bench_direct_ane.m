/* Direct AppleNeuralEngine.framework benchmark (bypassing CoreML) on masked_hybrid_b{1,16}. */
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <objc/message.h>
#include <dlfcn.h>
#include <stdio.h>
#include <sys/time.h>

static double now_ms(void) {
    struct timeval tv; gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e3 + tv.tv_usec * 1e-3;
}

static IOSurfaceRef make_surface(size_t bytes) {
    if (bytes < 4096) bytes = 4096;
    NSDictionary *props = @{
        @"IOSurfaceWidth": @(bytes),
        @"IOSurfaceHeight": @1,
        @"IOSurfaceBytesPerElement": @1,
        @"IOSurfaceBytesPerRow": @(bytes),
    };
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    if (s) {
        IOSurfaceLock(s, 0, NULL);
        memset(IOSurfaceGetBaseAddress(s), 0, IOSurfaceGetAllocSize(s));
        IOSurfaceUnlock(s, 0, NULL);
    }
    return s;
}

static size_t layout_bytes(NSDictionary *d) {
    size_t w = [d[@"Width"] unsignedLongValue];
    size_t h = [d[@"Height"] unsignedLongValue];
    size_t c = [d[@"Channels"] unsignedLongValue];
    size_t rs = [d[@"RowStride"] unsignedLongValue];
    size_t ps = [d[@"PlaneStride"] unsignedLongValue];
    size_t b = [d[@"Batches"] unsignedLongValue];
    size_t bs = [d[@"BatchStride"] unsignedLongValue];
    size_t dep = [d[@"Depth"] unsignedLongValue];
    size_t n1 = ps * (c ? c : 1);
    size_t n2 = rs * (h ? h : 1) * (c ? c : 1);
    size_t n3 = bs * (b ? b : 1) * (dep ? dep : 1);
    size_t n = n1 > n2 ? n1 : n2;
    if (n3 > n) n = n3;
    printf("    tensor %-8s: W=%zu H=%zu C=%zu B=%zu rs=%zu ps=%zu bs=%zu -> %zu bytes\n",
           [d[@"Name"] UTF8String], w, h, c, b, rs, ps, bs, n);
    return n;
}

static void bench_direct(const char *mlmodelc_dir, int B, int iters) {
    @autoreleasepool {
        NSString *dir = [NSString stringWithUTF8String:mlmodelc_dir];
        NSData *milData = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"model.mil"]];
        NSData *wData   = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"weights/weight.bin"]];
        if (!milData || !wData) { printf("Missing model.mil or weight.bin in %s\n", mlmodelc_dir); return; }

        NSDictionary *weights = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wData}};

        Class cDesc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        Class cMod  = NSClassFromString(@"_ANEInMemoryModel");
        Class cCli  = NSClassFromString(@"_ANEClient");
        Class cReq  = NSClassFromString(@"_ANERequest");
        Class cSurf = NSClassFromString(@"_ANEIOSurfaceObject");

        double t0 = now_ms();
        id desc = ((id(*)(id,SEL,id,id,id))objc_msgSend)(cDesc, sel_registerName("modelWithMILText:weights:optionsPlist:"), milData, weights, nil);
        id model = ((id(*)(id,SEL,id))objc_msgSend)(cMod, sel_registerName("inMemoryModelWithDescriptor:"), desc);
        unsigned int qos = 0x21; /* QOS_CLASS_USER_INTERACTIVE */
        NSError *err = nil;
        BOOL cached = ((BOOL(*)(id,SEL))objc_msgSend)(model, sel_registerName("compiledModelExists"));
        BOOL loaded_ok = NO;
        if (cached) {
            loaded_ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(model, sel_registerName("loadWithQoS:options:error:"), qos, @{}, &err);
        }
        if (!loaded_ok) {
            NSString *hexId = ((id(*)(id,SEL))objc_msgSend)(model, sel_registerName("hexStringIdentifier"));
            NSString *tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hexId];
            NSFileManager *fm = [NSFileManager defaultManager];
            [fm createDirectoryAtPath:[tmpDir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
            [milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
            [wData writeToFile:[tmpDir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
            err = nil;
            BOOL comp = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(model, sel_registerName("compileWithQoS:options:error:"), qos, @{}, &err);
            [fm removeItemAtPath:tmpDir error:nil];
            if (!comp) { printf("COMPILE FAIL %s: %s\n", mlmodelc_dir, err.localizedDescription.UTF8String); return; }
            err = nil;
            loaded_ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(model, sel_registerName("loadWithQoS:options:error:"), qos, @{}, &err);
            if (!loaded_ok) { printf("LOAD FAIL %s: %s\n", mlmodelc_dir, err.localizedDescription.UTF8String); return; }
        }
        double load_ms = now_ms() - t0;

        id loaded = ((id(*)(id,SEL))objc_msgSend)(model, sel_registerName("model"));
        NSDictionary *attrs = ((id(*)(id,SEL))objc_msgSend)(loaded, sel_registerName("modelAttributes"));
        NSArray *nets = attrs[@"NetworkStatusList"];
        NSDictionary *net0 = nets[0];
        NSArray *inList = net0[@"LiveInputList"];
        NSArray *outList = net0[@"LiveOutputList"];
        printf("=== Direct ANE: %s (load=%.1fms, cached=%d) ===\n", dir.lastPathComponent.UTF8String, load_ms, (int)cached);

        NSMutableArray *inObjs = [NSMutableArray new], *inIdx = [NSMutableArray new];
        NSMutableArray *outObjs = [NSMutableArray new], *outIdx = [NSMutableArray new];
        IOSurfaceRef surfs[8]; int nsurf = 0;

        for (NSUInteger i = 0; i < inList.count; i++) {
            size_t nb = layout_bytes(inList[i]);
            IOSurfaceRef s = make_surface(nb);
            surfs[nsurf++] = s;
            id obj = ((id(*)(id,SEL,IOSurfaceRef))objc_msgSend)(cSurf, sel_registerName("objectWithIOSurface:"), s);
            [inObjs addObject:obj];
            [inIdx addObject:@(i)];
        }
        for (NSUInteger i = 0; i < outList.count; i++) {
            size_t nb = layout_bytes(outList[i]);
            IOSurfaceRef s = make_surface(nb);
            surfs[nsurf++] = s;
            id obj = ((id(*)(id,SEL,IOSurfaceRef))objc_msgSend)(cSurf, sel_registerName("objectWithIOSurface:"), s);
            [outObjs addObject:obj];
            [outIdx addObject:@(i)];
        }

        id req = ((id(*)(id,SEL,id,id,id,id,id,id,id,id))objc_msgSend)(
            cReq, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:"),
            inObjs, inIdx, outObjs, outIdx, nil, nil, @0, nil);

        id client = ((id(*)(id,SEL))objc_msgSend)(cCli, sel_registerName("sharedConnection"));
        err = nil;
        BOOL mapped = ((BOOL(*)(id,SEL,id,id,BOOL,NSError**))objc_msgSend)(
            client, sel_registerName("mapIOSurfacesWithModel:request:cacheInference:error:"),
            loaded, req, YES, &err);
        if (!mapped) { printf("MAP FAIL: %s\n", err.localizedDescription.UTF8String); return; }

        /* Session hint */
        ((BOOL(*)(id,SEL,id,id,id,id,NSError**))objc_msgSend)(
            client, sel_registerName("sessionHintWithModel:hint:options:report:error:"),
            loaded, @"ANEHintClientSessionStart", @{}, nil, &err);

        /* Benchmark Direct path */
        for (int w = 0; w < 10; w++) {
            err = nil;
            BOOL ok = ((BOOL(*)(id,SEL,id,id,id,unsigned int,NSError**))objc_msgSend)(
                client, sel_registerName("doEvaluateDirectWithModel:options:request:qos:error:"),
                loaded, @{}, req, qos, &err);
            if (!ok) { printf("DIRECT EVAL FAIL: %s\n", err.localizedDescription.UTF8String); break; }
        }
        double b0 = now_ms();
        for (int i = 0; i < iters; i++) {
            err = nil;
            ((BOOL(*)(id,SEL,id,id,id,unsigned int,NSError**))objc_msgSend)(
                client, sel_registerName("doEvaluateDirectWithModel:options:request:qos:error:"),
                loaded, @{}, req, qos, &err);
        }
        double ms = (now_ms() - b0) / iters;
        double tps = (B * 256.0) / (ms * 1e-3);
        printf("  [Direct  ] lat=%6.3fms | %9.0f tok/s (%4.2fM tok/s)\n", ms, tps, tps / 1e6);

        /* Benchmark RealTime path if available */
        BOOL rt = ((BOOL(*)(id,SEL))objc_msgSend)(client, sel_registerName("beginRealTimeTask"));
        if (rt) {
            for (int w = 0; w < 10; w++) {
                err = nil;
                ((BOOL(*)(id,SEL,id,id,id,NSError**))objc_msgSend)(
                    client, sel_registerName("evaluateRealTimeWithModel:options:request:error:"),
                    loaded, @{}, req, &err);
            }
            double r0 = now_ms();
            for (int i = 0; i < iters; i++) {
                err = nil;
                ((BOOL(*)(id,SEL,id,id,id,NSError**))objc_msgSend)(
                    client, sel_registerName("evaluateRealTimeWithModel:options:request:error:"),
                    loaded, @{}, req, &err);
            }
            double rms = (now_ms() - r0) / iters;
            double rtps = (B * 256.0) / (rms * 1e-3);
            printf("  [RealTime] lat=%6.3fms | %9.0f tok/s (%4.2fM tok/s)\n", rms, rtps, rtps / 1e6);
            ((BOOL(*)(id,SEL))objc_msgSend)(client, sel_registerName("endRealTimeTask"));
        }

        ((BOOL(*)(id,SEL,id,id,id,id,NSError**))objc_msgSend)(
            client, sel_registerName("sessionHintWithModel:hint:options:report:error:"),
            loaded, @"ANEHintClientSessionStop", @{}, nil, &err);
        ((void(*)(id,SEL,id,id))objc_msgSend)(client, sel_registerName("unmapIOSurfacesWithModel:request:"), loaded, req);
        ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(model, sel_registerName("unloadWithQoS:error:"), qos, &err);
        for (int i = 0; i < nsurf; i++) CFRelease(surfs[i]);
    }
}

int main(int argc, char **argv) {
    if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW | RTLD_GLOBAL)) {
        printf("dlopen ANE failed: %s\n", dlerror());
        return 1;
    }
    if (argc >= 3) {
        for (int i = 1; i + 1 < argc; i += 2) {
            int B = atoi(argv[i + 1]);
            int iters = (B <= 1) ? 300 : 100;
            bench_direct(argv[i], B, iters);
        }
    } else {
        bench_direct("model/pf_screener_b1.mlmodelc", 1, 300);
        bench_direct("model/pf_screener_b16.mlmodelc", 16, 100);
    }
    return 0;
}
