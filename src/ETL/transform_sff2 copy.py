import glob
import pandas as pd
import numpy as np
import datetime as dt
import re

RAW_DIR = '../../data/raw'
sff_files = glob.glob(RAW_DIR+'/SFF*.csv')









df = pd.concat([pd.read_csv(f, header=0, 
                            low_memory=False,
                            # usecols=[0,1,2,3],
                            # nrows=1000, 
                            parse_dates=[2,3], dayfirst=True, 
                            date_format='mixed',
                    thousands=',', quotechar='"', encoding='cp1252') for f in sff_files])\
                    .reset_index(drop=True)

### COLUMN <N> <NAME>
###
### dtype [strlen], ...

### ------------------------------------------------------- ###

### COLUMN 0 "Id"
### 
### int64 [8], non-null, unique; RFB race id

### ------------------------------------------------------- ###

### COLUMN 1 "Course"
###
### str [24], non-null; racecourse (country)

### Only GB&I from 2020
### Drop non-GB&I
### Recode NI as IRE to match RP
### Drop " (IRE)" as course names are unique across GB&I

def fCountry(x):
    y = re.search(r' \(([A-Z]+)\)', x)
    return y.group(1) if y else 'GB'


df['Country'] = df.Course.apply(fCountry)
df.loc[df.Country=='NI', 'Country'] = 'IRE'
df = df[(df.Country=='GB') | (df.Country=='IRE')]
df.loc[:, 'Course'] = df['Course'].apply(lambda x: x.removesuffix(' (IRE)')
                                         .removesuffix(' (NI)'))

### COLUMN 1' "Course"
###
### str [16], non-null; racecourse

### ------------------------------------------------------- ###

### COLUMN 2 "RaceDate"
###
### datetime64[ns], non-null; date of the race

""" https://stackoverflow.com/questions/61330414/pandas-astype-with-date-or-datetime/75990548#75990548
"""
df['Date'] = df['RaceDate'].dt.date

### COLUMN 2' "Date"
###
### datetime.date, YYYY-MM-DD [10], non-null; date of the race

### ------------------------------------------------------- ###

### COLUMN 3 "RaceTime"
###
### datetime64[ns], non-null; time of the race

df['Time'] = df['RaceTime'].dt.time

### COLUMN 3' "Time"
###
### datetime.time, HH:MM:SS [8], non-null; time of the race

### ------------------------------------------------------- ###

### COLUMN 4 "Race"
###
### str [136], non-null; race title

### Derive flags for standard RP abbrevs for GB&I

# Maiden Chases are now called Beginners Chases
df['Md'] = df.Race.str.contains('Maiden') | df.Race.str.contains('Beginner')
df['Nv'] = df.Race.str.contains('Novice')
df['Hc'] = df.Race.str.contains('Handicap')

df['F'] = df.Race.str.contains('Fillies')
df['M'] = df.Race.str.contains('Mares')

### Pattern races (not watertight)
def fG(x):
    y = re.search(r'(Group [123]\)|Grade [123ABC])', x)
    z = y.group(0)[6] if y else ''
    return z

df['Pat'] = df.Race.apply(fG).\
            replace({'A':'1', 'B':'2','C':'3'}) # older Grades
df.loc[df.Race.str.contains('Listed'), 'Pat'] = 'L'

### ... plus some other flags

# df['CG'] = df.Race.str.contains('Colts & Geldings') | df.Race.str.contains('Colts And Geldings')
# df['C'] = df.Race.str.contains('\(Colts\)')
# df['CF'] = df.Race.str.contains('Colts & Fillies') | df.Race.str.contains('Colts And Fillies')
# df['NG'] = df.Race.str.contains('No Geldings')

### ------------------------------------------------------- ###

### COLUMN 5 "Type" DROP
###
### str [1], nullable; race type

### Derive flags for standard RP abbrevs for GB&I
df['H'] = ~df.Type.isna() & (df.Type == 'h')
df['Ch'] = ~df.Type.isna() & (df.Type == 'c')
df['NHF'] = ~df.Type.isna() & (df.Type == 'b')

### ... plus some other flags
df['Flat'] = df.Type.isna()

### ------------------------------------------------------- ###

### COLUMN 6 "Class"
###
### float, nullable; race class

### Class null => IRE

### Clean 3 races at Dun and 2 at Gal
# Class 47 Dun 14/02/24 ... Class 50 Gal .. [not checked on RP]
df.loc[(df.Class==47)|(df.Class==50), 'Class'] = np.nan

### Wcn null <- 5
df.loc[df.Class.isna() & (df.Course=='Wincanton'), 'Class'] = 5

### Yor null <- 1
df.loc[df.Class.isna() & (df.Course=='York'), 'Class'] = 1

### Crt null should be Gor
df.loc[df.Class.isna() & (df.Course=='Cartmel'), ['Course', 'Country']]\
       = ['Gowran Park', 'IRE']

### Class 0 is alt for null IRE 2025-26
df.loc[df.Class==0, 'Class'] = np.nan

### ------------------------------------------------------- ###

### COLUMN 7 "AgeLimit" DROP
###
### str[10], non-nullable; age range

df['AgeMin'] = [ float(x[:x.find('Y')]) for x in df.AgeLimit ]
df['AgeMax'] = [ float(x[:x.find('Y')]) if x.endswith('only') 
                else float(x[x.rfind('Y')-1]) if x.find('to') > 0    # < 10
                else np.nan for x in df.AgeLimit ]

# df[['AgeLimit','AgeMin','AgeMax']].drop_duplicates()

### ------------------------------------------------------- ###

### COLUMN 8 "Prize"
###
### float, non-nullable; winner's prize in local currency

### EUR in IRE inc NI

### non-zero

### prize money is not comparable between GB&I so no point in converting

### ------------------------------------------------------- ###

### COLUMN 9 "Ran"
###
### int, non-nullable; no. runners at start

### (refused to run, may have been considered NR by some bookies)

### ------------------------------------------------------- ###

### COLUMN 10 "Distance" DROP
###
### str[11], non-nullable; distance as m f y

### ------------------------------------------------------- ###

### COLUMN 11 "Yards"
###
### int, non-nullable; distance in yards

### Furlongs to nearest 1/2
df['Furlongs'] = np.round(df.Yards / 110) / 2

### ------------------------------------------------------- ###

### COLUMN 12 "Going"
###
### str[74], non-nullable; going description

df['Going0'] = df.Going

""" https://stackoverflow.com/questions/28896769/vectorize-conditional-assignment-in-pandas-dataframe
"""

### AW surfaces
df['AW'] = np.where(df.Going.str.contains('AW')|
                    df.Going.str.contains('Standard'), 'AW', '')
df.loc[df.Going.str.contains(r'Tapet[as]'), 'AW'] = 'Tapeta'
df.loc[df.Going.str.contains('Sand'), 'AW'] = 'Sand'
df.loc[df.Going.str.contains('Polytrack'), 'AW'] = 'Polytrack'
df.loc[df.Going.str.contains('Fibresand'), 'AW'] = 'Fibresand'

### (AW) surface not specified -> Southwell
assert(df.Course[(df.Going=='Standard (AW)')|(df.Going=='Standard / Slow (AW)')]\
    .unique()==np.array('Southwell'))
### Fibresand before 7 Dec 2021. then Tapeta (Flat)
df.loc[(df.Date<dt.date(2021, 12, 7))&(df.Course=='Southwell')&(df.Type.isna()),
       'AW'] = 'Fibresand'
df.loc[(df.Date>=dt.date(2021, 12, 7))&(df.Course=='Southwell')&(df.Type.isna()),
       'AW'] = 'Tapeta'

### surface and (AW) not specified at other AW tracks ... TODO
### use pd.cut or np.select based on rp.com
### df.Course[df.AW=='AW'].unique()
### AW defaults to 'AW' for now

### AW going
AW = (df.AW != '')
df.loc[AW, 'Going0'] = np.select(
    [df[AW].Going.str.contains('Standard / Slow'),
     df[AW].Going.str.contains('Standard / Fast'),
     df[AW].Going.str.contains('Standard'),
     df[AW].Going.str.contains('Slow')],
     ['Standard / Slow', 'Standard / Fast', 'Standard', 'Slow'], 
### bumpers at Ncs may be run on the AW, generally GS
     'Good to Soft')

### AW bumpers not all GS ... TODO
### df[['Going','AW','Going0','Course']][(df.AW!='')&(df.Type=='b')].drop_duplicates()
### df.Going[(df.AW!='')&(df.Going.str.contains('Good'))].value_counts()
     
### straight courses
### typically, going description ends with:
###   (str), (Str), (Straight), Straight NOT Straight)
df['Str'] = df.Going.str.endswith('(str)') |\
            df.Going.str.endswith('(Str)') |\
            df.Going.str.endswith('-Str') |\
            df.Going.str.endswith('(Straight)') |\
            df.Going.str.endswith('Straight')
### delete these from Going0                                
df.loc[df.Str, 'Going0'] = df[df.Str].Going0.str\
            .replace(r'\(str\)|\(Str\)|-Str|\(Straight\)|Straight', '', regex=True)

### handle Hurdle/Chase TODO

### handle secondary going parentheticals TODO

### delete parentheticals \(*\)
df.loc[~AW, 'Going0'] = df[~AW].Going0.str.replace(r'[(][\s\S]*[)]','',regex=True)

### trailing spaces
df.loc[~AW, 'Going0'] = df[~AW].Going0.str.replace(r'\s+[-\s]*$','',regex=True)

### finish up
df.loc[~AW, 'Going0'] = df[~AW].Going0.str\
                        .replace(r'[ (]*Good in Places[ )]*','',regex=True)
df.loc[~AW, 'Going0'] = df[~AW].Going0.str\
                        .replace(r'[ (]*Good to Soft in places[ )]*','',regex=True)

idx = (df.Going0=='Round good; straight good to yielding')
df.loc[idx, 'Going0'] =\
    np.select([df[idx].Str, ~(df[idx].Str)], ['Good','Good to Yielding'])

### handle secondary on these TODO
idx = (df.Going0=='Hurdle: good-yielding in places; chase: yielding')
df.loc[idx, 'Going0'] =\
    np.select([df[idx].Type=='h', ~(df[idx].Type=='c')], ['Good','Yielding'], 
### default for bumpers run on hurdle course
    'Good')

idx = (df.Going0=='Hurdle: good-good to yielding in places; chase: good to yielding')
df.loc[idx, 'Going0'] =\
    np.select([df[idx].Type=='h', ~(df[idx].Type=='c')], ['Good','Good to Yielding'], 
### default for bumpers run on hurdle course
    'Good')

### handle secondaries after - TODO
### delete for now
df.loc[~AW, 'Going0'] = df[~AW].Going0.str.replace(r'[-]+.+$','',regex=True)

# ### TODO

# firm 1.0
# goodtofirm 2.0 st/fst
# good 3.0 st
## goodtoyielding 3.5
# goodtosoft, yielding 4.0 st / slw
## yieldingtosoft 4.5
# soft 5.0 slw
## softtoheavy 5.5 [verysoft (FR)]
# heavy 6.0

# def fGoingNum(x):
#     y = x.replace('goodtofirm','2.0').\
#             replace('goodtoyielding','3.5').\
#             replace('goodtosoft','4.0').\
#             replace('yieldingtosoft','4.5').\
#             replace('softtoheavy','5.5').\
#             replace('firm','1.0').\
#             replace('good','3.0').\
#             replace('yielding','4.0').\
#             replace('soft','5.0').\
#             replace('heavy','6.0').partition('|')
#     return float(y[0]) if y[2] == '' else (2.0 * float(y[0]) + float(y[2])) / 3.0

# df['GoingNum'] = df['Going'].apply(fGoing).apply(fGoingNum)

### ------------------------------------------------------- ###

### COLUMN 13 "Limit" DROP
###
### float, nullable (int); upper limit OR

### ------------------------------------------------------- ###

### COLUMN 14 "WinTime" DROP
###
### str[10], nullable; winning time of race

### ------------------------------------------------------- ###

### COLUMN 15 "Seconds"
###
### float, nullable; winning time of race

### ------------------------------------------------------- ###

### COLUMN 16 "FPos"
###
### str[2], nullable; finishing position

### imputation of FPos from Comments
idx = df.FPos.isna()
df.loc[idx, 'FPos'] =\
    np.select([
    df[idx]['Comments'].str.contains('pulled')|df[idx]['Comments'].str.contains('eased'),
    df[idx]['Comments'].str.contains('unseated')], ['P','U'], '')

### recode / tidyup non-finishers TODO

### FPos numeric (float) or nan (could recode as 0 or as df.Ran int)
df['FPosN'] = df.FPos.where(df.FPos.str.isnumeric(), np.nan).astype(float)

### ------------------------------------------------------- ###

### COLUMN 17 "DstBtn"
###
### str[4], nullable; distance beaten

### handle nan and ' ' 'dist' TODO

### recode text dh=0, nse=1/32, shd=1/16, hd=3/32, nk=1/8  TODO

### handle fractions (and whitespace) TODO



########## REORDER COLS

# df.drop('Type', axis=1, inplace=True)
# df.drop('AgeLimit', axis=1, inplace=True)
# df.drop('Distance', axis=1, inplace=True)
# df.drop('Limit', axis=1, inplace=True)
# df.drop('WinTime', axis=1, inplace=True)
