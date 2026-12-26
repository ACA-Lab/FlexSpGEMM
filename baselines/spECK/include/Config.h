#pragma once
namespace Config {
enum SpGEMMMethods { AutoSpGEMM = 0, HashSpGEMM = 1, DenseSpGEMM = 2 };

enum SortModes { None = 0, Separate = 1, InPlace = 2, Auto = 3, CubSegmentedSort = 4 };

} // namespace Config
