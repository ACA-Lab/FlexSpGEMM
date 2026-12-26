#pragma once
class Timings {
  public:
    bool measureAll = true;
    bool measureCompleteTime = true;
    float init;
    float countProducts;
    float loadBalanceCounting;
    float globalMapsCounting;
    float spGEMMCounting;
    float allocC;
    float loadBalanceNumeric;
    float globalMapsNumeric;
    float spGEMMNumeric;
    float sorting;
    float cleanup;
    float complete;
};
