
from yield_predictor import predict_yield

result = predict_yield(
    area="India",
    crop="Rice,paddy",
    year=2026,
    rainfall=1083,
    pesticides=5000,
    temperature=25
)

print("\nKISANMITRA - PREDICTION TEST")
print("----------------------------")
print("Country:", result["country"])
print("Crop:", result["crop"])
print("Year:", result["year"])
print("Estimated Yield:", result["estimated_yield_hg_ha"], "hg/ha")
