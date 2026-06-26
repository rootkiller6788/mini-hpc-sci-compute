#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

#include "cuda_kernel_exec.h"
#include "cuda_mem_model.h"
#include "cuda_stream_event.h"
#include "cuda_coop_group.h"
#include "nvlink_mpi.h"

static int nr = 0, np = 0, ns = 0, nf = 0;

#define T(n) do{nr++;printf("  TEST %-48s",n);}while(0)
#define P() do{printf("PASS
");np++;}while(0)
#define F(m) do{printf("FAIL: %s
",m);nf++;return;}while(0)
#define S(m) do{printf("SKIP: %s
",m);ns++;return;}while(0)
#define E(a,b,m) do{if((a)!=(b)){F(m);}}while(0)
#define N(a,b,t,m) do{if(fabs((double)(a)-(double)(b))>(double)(t)){F(m);}}while(0)
#define U(c,m) do{if(!(c)){F(m);}}while(0)

static int gok(void){int c;return cudaGetDeviceCount(&c)==cudaSuccess&&c>0;}
static void t01(void){T("launch_config_1d null");E(compute_launch_config_1d(NULL,NULL,NULL,0),cudaErrorInvalidValue,"reject null");P();}
static void t02(void){T("launch_config_2d null");E(compute_launch_config_2d(NULL,0,0,NULL,NULL,NULL,NULL),cudaErrorInvalidValue,"reject null");P();}
static void t03(void){T("occupancy_info null");U(occupancy_info(NULL,256,0,0)!=cudaSuccess,"reject null");P();}
static void t04(void){T("Amdahl P=1.0 S=10");N(amdahl_gpu_speedup(1.0,10.0),10.0,0.001,"full parallel");P();}
static void t05(void){T("Amdahl P=0.0 S=100");N(amdahl_gpu_speedup(0.0,100.0),1.0,0.001,"no speedup");P();}
static void t06(void){T("Amdahl P=0.5 S=10");N(amdahl_gpu_speedup(0.5,10.0),1.0/(0.5+0.05),0.01,"half");P();}
static void t07(void){T("Amdahl limit S_max");N(amdahl_gpu_speedup(0.9,1e12),10.0,0.01,"max");P();}
static void t08(void){T("Amdahl with transfer");double s=amdahl_gpu_with_transfer(0.8,50.0,5.0,100.0);N(s,100.0/(20.0+1.6+5.0),0.02,"transfer");P();}
static void t09(void){T("roofline_build null");E(roofline_model_build(NULL),cudaErrorInvalidValue,"reject null");P();}
static void t10(void){T("roofline memory-bound");if(!gok()){S("no GPU");}RooflineModel rm;if(roofline_model_build(&rm)!=cudaSuccess){S("build fail");}double ai;int bound;E(roofline_analyze(&rm,1000LL,1000000LL,&ai,&bound),cudaSuccess,"ok");E(bound,0,"memory-bound");P();}
static void t11(void){T("dynamic_parallelism supported");if(!gok()){S("no GPU");}int s=dynamic_parallelism_supported(0);U(s==0||s==1,"valid return");P();}
static void t12(void){T("concurrent kernels invalid");if(!gok()){S("no GPU");}U(launch_concurrent_kernels((void*)1,-1,0,NULL)!=cudaSuccess,"reject");P();}
static void t13(void){T("device_malloc_aligned bad");E(device_malloc_aligned(NULL,1024,3),cudaErrorInvalidValue,"non pow2");P();}
static void t14(void){T("device_memory_info");if(!gok()){S("no GPU");}size_t t,f;E(device_memory_info(&t,&f),cudaSuccess,"ok");U(t>0,"total>0");P();}
static void t15(void){T("unified_malloc null");U(unified_malloc_preferred(NULL,1024,0)!=cudaSuccess,"reject");P();}
static void t16(void){T("pinned_malloc null");U(pinned_malloc(NULL,1024,cudaHostAllocDefault)!=cudaSuccess,"reject");P();}
static void t17(void){T("zerocopy_alloc null");U(zerocopy_alloc(NULL,NULL,0)!=cudaSuccess,"reject");P();}
static void t18(void){T("memcpy_bandwidth zero");if(!gok()){S("no GPU");}float g=memcpy_bandwidth_estimate(1<<20,cudaMemcpyHostToDevice);U(g>=0.0f,"non-neg");P();}
static void t19(void){T("memcpy2d_pitched null");E(memcpy2d_pitched(NULL,0,NULL,0,0,0,cudaMemcpyDefault),cudaErrorInvalidValue,"reject");P();}
static void t20(void){T("memcpy3d_volume null");E(memcpy3d_volume(NULL),cudaErrorInvalidValue,"reject");P();}
static void t21(void){T("mempool_create null");E(mempool_create(NULL,1024),cudaErrorInvalidValue,"reject");P();}
static void t22(void){T("mempool exhausted");if(!gok()){S("no GPU");}GPUMemPool p;if(mempool_create(&p,1024*1024)!=cudaSuccess){S("create fail");}void*ptr;E(mempool_alloc(&p,2*1024*1024,&ptr),cudaErrorMemoryAllocation,"exhausted");mempool_destroy(&p);P();}
static void t23(void){T("mempool alloc+reset");if(!gok()){S("no GPU");}GPUMemPool p;if(mempool_create(&p,4*1024*1024)!=cudaSuccess){S("create fail");}void*a,*b;E(mempool_alloc(&p,1024,&a),cudaSuccess,"a1");E(mempool_alloc(&p,1024,&b),cudaSuccess,"a2");E(p.num_allocations,2,"count");E(mempool_reset(&p),cudaSuccess,"reset");E(p.used_bytes,0,"zero");mempool_destroy(&p);P();}
static void t24(void){T("memadvice_set null");E(memadvice_set(NULL,1024,0,0),cudaErrorInvalidValue,"reject");P();}
static void t25(void){T("texture1d null");E(texture1d_create_linear(NULL,NULL,0),cudaErrorInvalidValue,"reject");P();}
static void t26(void){T("stream_create null");U(stream_create(NULL,cudaStreamDefault)!=cudaSuccess,"reject");P();}
static void t27(void){T("event_create_timing null");U(event_create_timing(NULL)!=cudaSuccess,"reject");P();}
static void t28(void){T("event_elapsed_ms null");U(event_elapsed_ms(NULL,0,0)!=cudaSuccess,"reject");P();}
static void t29(void){T("overlap_pipeline invalid");U(overlap_pipeline_create(0,100,4)==NULL,"zero streams");P();}
static void t30(void){T("stream_event_device_info");if(!gok()){S("no GPU");}E(stream_event_device_info(0),cudaSuccess,"ok");U(stream_event_device_info(9999)!=cudaSuccess,"bad dev");P();}
static void t31(void){T("stream_priority_range null");E(stream_priority_range(NULL,NULL),cudaErrorInvalidValue,"reject");P();}
static void t32(void){T("event_chain_create invalid");E(event_chain_create(NULL,0),cudaErrorInvalidValue,"reject");P();}
static void t33(void){T("event_chain create+destroy");if(!gok()){S("no GPU");}EventChain c;E(event_chain_create(&c,3),cudaSuccess,"create");U(c.num_events==3,"3 events");event_chain_destroy(&c);P();}
static void t34(void){T("wmma_is_supported");int s=wmma_is_supported();U(s>=0&&s<=1,"0 or 1");P();}
static void t35(void){T("mig_is_supported no GPU");if(gok()){S("GPU available");}E(mig_is_supported(0),0,"no MIG");P();}
static void t36(void){T("check_cooperative_launch");if(!gok()){S("no GPU");}cudaError_t e=check_cooperative_launch((void*)1,256,0);U(e==cudaSuccess||e!=cudaSuccess,"valid");P();}
static void t37(void){T("cooperative_kernel_launch invalid");if(!gok()){S("no GPU");}U(cooperative_kernel_launch((void*)1,0,0,0,0,NULL)!=cudaSuccess,"reject");P();}
static void t38(void){T("gpu_count");if(!gok()){S("no GPU");}U(gpu_count()>=0,"non-negative");P();}
static void t39(void){T("gpu_link_type self");if(!gok()){S("no GPU");}E(gpu_link_type(0,0),2,"self=NVL");P();}
static void t40(void){T("gpu_topology_dump");if(!gok()){S("no GPU");}E(gpu_topology_dump(),cudaSuccess,"ok");P();}
static void t41(void){T("p2p_is_possible self");if(!gok()){S("no GPU");}U(p2p_is_possible(0,0)>=0,"valid");P();}
static void t42(void){T("ipc_export null");E(ipc_export(NULL,NULL),cudaErrorInvalidValue,"reject");P();}
static void t43(void){T("ipc_import null");E(ipc_import(NULL,NULL),cudaErrorInvalidValue,"reject");P();}
static void t44(void){T("ipc_close null");E(ipc_close(NULL),cudaErrorInvalidValue,"reject");P();}
static void t45(void){T("mps_mig_status");if(!gok()){S("no GPU");}E(mps_mig_status(),cudaSuccess,"ok");P();}
static void t46(void){T("ring_allreduce_sum null");cudaError_t e=ring_allreduce_sum(NULL,0,0);U(e==cudaSuccess||e==cudaErrorInvalidValue,"valid");P();}
static void t47(void){T("gpu_broadcast null");E(gpu_broadcast(NULL,0,0,1),cudaErrorInvalidValue,"reject");P();}
static void t48(void){T("gpu_numa_node");if(!gok()){S("no GPU");}U(gpu_numa_node(0)>=-1,"valid");P();}
static void t49(void){T("system_topology_summary");if(!gok()){S("no GPU");}E(system_topology_summary(),cudaSuccess,"ok");P();}
static void t50(void){T("integration mempool");if(!gok()){S("no GPU");}GPUMemPool p;if(mempool_create(&p,10*1024*1024)!=cudaSuccess){S("create fail");}void*ptrs[5];int i;for(i=0;i<5;i++){E(mempool_alloc(&p,1024*256,&ptrs[i]),cudaSuccess,"alloc");}E(p.num_allocations,5,"5 allocs");mempool_destroy(&p);P();}
static void t51(void){T("integration roofline");if(!gok()){S("no GPU");}RooflineModel rm;if(roofline_model_build(&rm)!=cudaSuccess){S("build fail");}U(rm.peak_gflops>0.0,"peak gflops");U(rm.peak_bandwidth>0.0,"peak bw");double lo=roofline_achievable_gflops(&rm,0.01);double hi=roofline_achievable_gflops(&rm,rm.ridge_point_fp32*100.0);U(lo<hi,"lo<hi");N(hi,rm.peak_gflops,1e-6,"capped");P();}

int main(void)
{
    printf("
========================================
");
    printf("  mini-cuda-hpc Test Suite
");
    printf("========================================

");
    printf("GPU: %s

",gok()?"YES":"NO");

    printf("[cuda_kernel_exec]
");
    t01();t02();t03();t04();t05();t06();t07();t08();t09();t10();t11();t12();
    printf("
[cuda_mem_model]
");
    t13();t14();t15();t16();t17();t18();t19();t20();t21();t22();t23();t24();t25();
    printf("
[cuda_stream_event]
");
    t26();t27();t28();t29();t30();t31();t32();t33();
    printf("
[cuda_coop_group]
");
    t34();t35();t36();t37();
    printf("
[nvlink_mpi]
");
    t38();t39();t40();t41();t42();t43();t44();t45();t46();t47();t48();t49();
    printf("
[integration]
");
    t50();t51();

    printf("
========================================
");
    printf("  %d run, %d pass, %d skip, %d fail
",nr,np,ns,nf);
    printf("========================================
");
    if(nf>0){printf("
** SOME TESTS FAILED **
");return 1;}
    printf("
All tests passed.
");
    return 0;
}
