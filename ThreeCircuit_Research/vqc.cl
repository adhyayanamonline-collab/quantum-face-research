// Exact real state-vector simulation. Each work item owns one four-qubit circuit.
// RY layers and controlled-X gates preserve real amplitudes.
constant int masks[8] = {1,2,4,8,3,6,12,9};

inline void rotate_pair(float *a, int q, float c, float s) {
    int bit=1<<q;
    for(int p=0;p<8;p++){
        int i=(p & (bit-1)) | ((p & ~(bit-1))<<1);
        int j=i+bit;
        float u=a[i],v=a[j];
        a[i]=c*u-s*v;
        a[j]=s*u+c*v;
    }
}
inline void apply_cnot(float *a, global const int *order){
    float buf[16];
    for(int i=0;i<16;i++) buf[i]=a[order[i]];
    for(int i=0;i<16;i++) a[i]=buf[i];
}
kernel void run(global const float *angles, global const int *perms,
                global const float *upstream, global float *out, int reverse){
    int id=get_global_id(0), topology=(id/16)%3;
    global const int *map=perms+topology*96;
    float state[16]={1.f},adj[16];
    for(int r=0;r<4;r++){
        for(int q=0;q<4;q++){
            float c, s=sincos(angles[16*id+4*r+q]*.5f,&c);
            rotate_pair(state,q,c,s);
        }
        if(r<3) apply_cnot(state,map+32*r);
    }
    if(!reverse){
        for(int k=0;k<8;k++){
            float z=0.f;
            for(int i=0;i<16;i++) z+=((popcount(i&masks[k])&1)?-1.f:1.f)*state[i]*state[i];
            out[8*id+k]=z;
        }
        return;
    }
    // dL/d(psi_i) for diagonal Pauli observables.
    for(int i=0;i<16;i++){
        float sum=0.f;
        for(int k=0;k<8;k++) sum+=((popcount(i&masks[k])&1)?-1.f:1.f)*upstream[8*id+k];
        adj[i]=2.f*state[i]*sum;
    }
    for(int r=3;r>=0;r--){
        if(r<3){ apply_cnot(state,map+32*r+16); apply_cnot(adj,map+32*r+16); }
        for(int q=3;q>=0;q--){
            int bit=1<<q;
            float grad=0.f;
            for(int i=0;i<16;i++) grad+=adj[i]*((i&bit)?1.f:-1.f)*state[i^bit];
            out[16*id+4*r+q]=.5f*grad;
            float c, s=sincos(angles[16*id+4*r+q]*.5f,&c);
            rotate_pair(state,q,c,-s);
            rotate_pair(adj,q,c,-s);
        }
    }
}

