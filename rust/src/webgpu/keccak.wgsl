// Keccak-f[1600]. One invocation absorbs one message. Atomic stores allow
// two digests to share a word when a custom digest length is not aligned.
@group(0) @binding(0) var<storage,read_write> dst:array<atomic<u32>>;
@group(0) @binding(1) var<storage,read> src:array<u32>;

fn rol(x:u64,n:u32)->u64 {
    return (x<<n)|(x>>((64u-n)&63u));
}

const ROTATION = array<u32,25>(0,1,62,28,27,36,44,6,55,20,3,10,43,25,39,41,45,15,21,8,18,2,61,56,14);
const ROUND_CONSTANTS = array<vec2u,24>(
    vec2u(0x1,0),vec2u(0x8082,0),vec2u(0x808a,0x80000000),vec2u(0x80008000,0x80000000),
    vec2u(0x808b,0),vec2u(0x80000001,0),vec2u(0x80008081,0x80000000),vec2u(0x8009,0x80000000),
    vec2u(0x8a,0),vec2u(0x88,0),vec2u(0x80008009,0),vec2u(0x8000000a,0),
    vec2u(0x8000808b,0),vec2u(0x8b,0x80000000),vec2u(0x8089,0x80000000),vec2u(0x8003,0x80000000),
    vec2u(0x8002,0x80000000),vec2u(0x80,0x80000000),vec2u(0x800a,0),vec2u(0x8000000a,0x80000000),
    vec2u(0x80008081,0x80000000),vec2u(0x8080,0x80000000),vec2u(0x80000001,0),vec2u(0x80008008,0x80000000));

@compute @workgroup_size(64) fn run(@builtin(global_invocation_id) tid:vec3u){
    let row=tid.x+4194240u*tid.y;
    if(row>=ROWS){return;}
    var a:array<u64,25>;
    for(var off=0u;off<=WIDTH;off+=RATE){
        for(var j=0u;j<RATE;j++){
            let pos=row*WIDTH+off+j;
            var b=select(0u,DOMAIN,off+j==WIDTH);
            if(off+j<WIDTH){b=(src[pos/4u]>>((pos%4u)*8u))&255u;}
            if(j+1u==RATE && off+j>=WIDTH){b^=128u;}
            a[j/8u]^=u64(b)<<(8u*(j%8u));
        }
        for(var r=0u;r<24u;r++){
            var c:array<u64,5>;
            var b:array<u64,25>;
            for(var x=0u;x<5u;x++){
                c[x]=a[x]^a[x+5u]^a[x+10u]^a[x+15u]^a[x+20u];
            }
            for(var i=0u;i<25u;i++){
                let x=i%5u;
                let y=i/5u;
                let d=c[(x+4u)%5u]^rol(c[(x+1u)%5u],1u);
                b[y+5u*((2u*x+3u*y)%5u)]=rol(a[i]^d,ROTATION[i]);
            }
            for(var i=0u;i<25u;i++){
                let block_start=5u*(i/5u);
                a[i]=b[i]^(~b[block_start+(i+1u)%5u]&b[block_start+(i+2u)%5u]);
            }
            let rc=ROUND_CONSTANTS[r];
            a[0]^=u64(rc.x)|(u64(rc.y)<<32u);
        }
    }
    for(var j=0u;j<DIGEST;j++){
        let byte=u32(a[j/8u]>>(8u*(j%8u)))&255u;
        let pos=row*DIGEST+j;
        atomicOr(&dst[pos/4u],byte<<((pos%4u)*8u));
    }
}
