static const float2 positions[3] = {
  float2(0.0, 0.5),
  float2(0.5, -0.5),
  float2(-0.5, -0.5),
};

static const float3 colors[3] = {
  float3(1.0, 0.0, 0.0),
  float3(0.0, 1.0, 0.0),
  float3(0.0, 0.0, 1.0),
};

struct VertexOutput {
  float4 position : SV_Position;
  [[vk::location(0)]]
  float3 color;
};

[shader("vertex")]
VertexOutput vert(uint vertexID: SV_VertexID) {
  VertexOutput out;
  out.position = float4(positions[vertexID], 0.0, 1.0);
  out.color = colors[vertexID];
  return out;
}
