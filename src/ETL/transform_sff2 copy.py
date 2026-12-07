import glob
import pandas as pd
import numpy as np
import datetime as dt
import re

RAW_DIR = '../../data/raw'
sff_files = glob.glob(RAW_DIR+'/SFF*.csv')


def fColumns(df):
    print(pd.DataFrame.from_dict({ 'column': df.columns.values, 
                            'dtype': df.dtypes.values,
                            'nmissing': df.isna().apply(sum).values}))
    return


def fCourseName(x):
    return x.removesuffix(' (NI)').removesuffix(' (IRE)')


def fGoing(x):
    return x.replace('AW','').lower().replace('-','').replace('sand','').\
            replace('tapeta','').replace('polytrack','').\
                replace(' in ','').replace(' on ','').replace('places','').replace('(str)','').\
                replace('(','|').replace(')','').replace(' ','').\
                replace('goyieldingodtoyielding','yielding').\
                replace('standard/slow','goodtosoft').\
                replace('standard','good').\
                replace('goodtioyielding','goodtoyielding').\
                replace('goodtofim','goodtofirm')
                

# firm 1.0
# goodtofirm 2.0
# good 3.0
## goodtoyielding 3.5
# goodtosoft, yielding 4.0
## yieldingtosoft 4.5
# soft 5.0
## softtoheavy 5.5
# heavy 6.0

def fGoingNum(x):
    y = x.replace('goodtofirm','2.0').\
            replace('goodtoyielding','3.5').\
            replace('goodtosoft','4.0').\
            replace('yieldingtosoft','4.5').\
            replace('softtoheavy','5.5').\
            replace('firm','1.0').\
            replace('good','3.0').\
            replace('yielding','4.0').\
            replace('soft','5.0').\
            replace('heavy','6.0').partition('|')
    return float(y[0]) if y[2] == '' else (2.0 * float(y[0]) + float(y[2])) / 3.0



df = pd.concat([pd.read_csv(f, header=0, nrows=1000, parse_dates=[2,3], dayfirst=True, 
                    thousands=',', quotechar='"', encoding='cp1252') for f in sff_files])\
                    .reset_index(drop=True)

# Territory is GB, IRE, NI(->IRE) only from 2020
def fTerritory(x):
    y = re.search(r' \(([A-Z]+)\)', x)
    return y.group(1) if y else 'GB'


df['Territory'] = df.CourseName.apply(fTerritory)
df.loc[df.Territory=='NI', 'Territory'] = 'IRE'
# df = df[(df.Territory=='GB') | (df.Territory=='IRE')]

##################################
df['CourseName'] = df['CourseName'].apply(fCourseName)

""" https://stackoverflow.com/questions/61330414/pandas-astype-with-date-or-datetime/75990548#75990548
"""
df['RaceDate'] = df['RaceDate'].dt.date
df['RaceTime'] = df['RaceTime'].dt.time

# df[['RaceId','CourseName','Territory','RaceDate','RaceTime']]

df['Md'] = df.Race.str.contains('Maiden')
df['Nv'] = df.Race.str.contains('Novice')
df['Hc'] = df.Race.str.contains('Handicap')

df['F'] = df.Race.str.contains('Fillies')
df['M'] = df.Race.str.contains('Mares')
df['CG'] = df.Race.str.contains('Colts & Geldings') | df.Race.str.contains('Colts And Geldings')
df['C'] = df.Race.str.contains('\(Colts\)')
df['CF'] = df.Race.str.contains('Colts & Fillies') | df.Race.str.contains('Colts And Fillies')
df['NG'] = df.Race.str.contains('No Geldings')

# df[['RaceId','Race','Md','Nv','Hc','F','M','CG','C','CF','NG']]

df['H'] = ~df.Type.isna() & (df.Type == 'h')
df['Ch'] = ~df.Type.isna() & (df.Type == 'c')
df['NHF'] = ~df.Type.isna() & (df.Type == 'b')
df['Flat'] = df.Type.isna()

# df[['RaceId','Type','H','Ch','NHF','Flat']]
df.drop('Type', axis=1, inplace=True)

# Class 47 Dun 14/02/24 ... Class 50 Gal ..
df.loc[(df.Class==47)|(df.Class==50), 'Class'] = np.nan

df['AgeMin'] = [ float(x[:x.find('Y')]) for x in df.AgeLimit ]
df['AgeMax'] = [ float(x[:x.find('Y')]) if x.endswith('only') 
                else float(x[x.rfind('Y')-1]) if x.find('to') > 0    # < 10
                else np.nan for x in df.AgeLimit ]

# df[['RaceId','Class','AgeLimit','AgeMin','AgeMax']]
df.drop('AgeLimit', axis=1, inplace=True)




Going_ = df['Going'].unique()
Going_ = Going_[Going_.argsort()]
print(Going_)

# AW False -> Turf for GB/IRE
df['AW'] = df.Going.str.contains('AW')

Going__ = [ fGoing(x) for x in Going_ ]

df['GoingNum'] = df['Going'].apply(fGoing).apply(fGoingNum)


