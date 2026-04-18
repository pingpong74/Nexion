
struct VertexOutput {
  [[vk::location(0)]]
  float3 color;
};

[shader("fragment")]
float4 frag(VertexOutput in) : SV_Target { return float4(in.color, 1.0); }
