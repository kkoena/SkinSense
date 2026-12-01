# Extra catalogues (e.g. Indian brands)

Put CSV files here to add products that aren't in the Sephora data. The app scores them with the
trained model from their ingredient lists (no retraining, no reviews needed).

Columns: `brand, product_name, category, price_inr, size, ingredients` (+ optional `country`, `source_url`, `product_id`).
Copy `data/lookups/india_products_template.csv` to start; delete the example row.

- `category`: Cleansers, Moisturizers, Treatments, Sunscreen, Eye Care, Masks or Toners
- `ingredients`: the full INCI list from the pack or the brand's official site, in the printed order
- `price_inr`: MRP in rupees · `size`: e.g. `30 ml`, `50 g`

Restart the app after editing. These products show "No reviews yet (prediction from ingredients only)".
