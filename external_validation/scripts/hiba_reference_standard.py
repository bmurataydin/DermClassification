"""Reference standard of the HIBA analysis set (clinical.diagnosis_confirm_type by class; Section 3.3, limitations).
Output: outputs/HIBA_reference_standard.xlsx
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402

from ext_common import OUT  # noqa: E402

he = pd.read_csv(os.path.join(OUT, 'HIBA_eligibility.csv'))
he = he[he.E6_first_image_of_lesion]
ct = pd.crosstab(he['clinical.diagnosis_confirm_type'].fillna('missing'), he.GT.map({0: 'benign', 1: 'malignant'}),
                 margins=True, margins_name='total')
print(ct.to_string())
ct.to_excel(os.path.join(OUT, 'HIBA_reference_standard.xlsx'), sheet_name='HIBA_confirm_type')
