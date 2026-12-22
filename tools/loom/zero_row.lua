-- -1 and each id outside the table go to the zero row, at index n_features.
-- The graph cannot do this: loom gives the result of where on ids as f32, and a gather needs i32.
if #features == 0 then
  error("features is empty: the host must skip a sentence with no token")
end
local ids = {}
for i = 1, #features do
  local id = features[i]
  if id < 0 or id >= n_features then id = n_features end
  ids[i] = id
end
