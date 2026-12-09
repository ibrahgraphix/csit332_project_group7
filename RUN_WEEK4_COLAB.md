# Week 4 run in Google Colab (the five OpenML datasets cannot be downloaded from my workspace)

1. Open colab.research.google.com, make a new notebook, and upload `component_a_group7_week4.zip`.
2. Run this in one cell:

```
!unzip -oq component_a_group7_week4.zip -d g7 && mv g7/component_a_group7_week4/* g7/
!pip -q install pandas scikit-learn
!cd g7/scripts && for s in adult bank_marketing; do python prepare_$s.py ../out || break; done
!cd g7/week4_shared_datasets/scripts && for s in porto_seguro aps_failure miniboone nomao higgs; do python prepare_$s.py ../../out || break; done
!cd g7/divergence && python make_divergence_table.py ../out
!cd g7/divergence && python divergence_auc.py ../out
!cd g7/out && zip -qr ../../week4_results.zip divergence splits logs
from google.colab import files
files.download("week4_results.zip")
```

3. Before step 2, open `g7/divergence/divergence_auc.py` and replace `LR_PARAMS`, `GB_PARAMS` with Component B's
   settings, and set `SETTINGS_CONFIRMED = True`. Without that, the AUC file is marked `settings_confirmed = False`.
4. Send me what the cell prints (and the zip) and I will check it against Group 1's table.
