

#数据预处理流程
/preprocess/process1_cygnss.py:基于设定的日期范围内的数据，提取每个观测数据的时间和经纬度，保存为features_startdate_enddate.csv：[Time, sp_lon, sp_lat]
/preprocess/process1_cygnss.py:基于设定的日期范围内的数据，提取每个观测数据的时间和经纬度、以及特征，保存为cygnss_dataset_startdate_enddate.npz：将 ddm (N, 17, 11)、scalar (N, 15)、label (N,)、time、lon、lat 
DTU18_label.py:提取平均海面高MSSH
DTU23_label.py:提取海洋潮汐模型Tide
/datas_cygnss/data_withMSSHTide__startdate_enddate.csv:[Time, sp_lon, sp_lat, sea_level, tide, ssh_tide]


