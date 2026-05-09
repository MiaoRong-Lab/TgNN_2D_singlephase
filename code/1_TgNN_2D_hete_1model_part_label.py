# -*- coding: utf-8 -*-
"""
Partially labeled TgNN experiment for 2-D heterogeneous single-phase flow.
"""




import torch
from torch.nn import Linear,Tanh,Sequential,ReLU,Softplus
import torch.nn.functional as F
from torch.autograd import Variable
import torch.utils.data as Data
import torch.nn as nn
import torch.nn.functional as func
import random

from pyDOE import lhs
import math
import numpy as np

import matplotlib.pyplot as plt



import matplotlib.gridspec as gridspec


import time
from scipy.interpolate import griddata

import re
import os
import os.path
import operator
import shutil
import subprocess

import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def run_modflow():
    executable = os.environ.get('MF2005_EXE')
    candidates = [
        executable,
        os.path.join(PROJECT_ROOT, 'mf2005.exe'),
        os.path.join(PROJECT_ROOT, 'mf2005'),
        shutil.which('mf2005'),
        shutil.which('mf2005.exe'),
    ]
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            subprocess.run([candidate, 'singlephase.mfn'], check=True)
            return
    raise FileNotFoundError(
        'MODFLOW-2005 executable not found. Set MF2005_EXE or add mf2005 to PATH.'
    )



################################################################################
#####定义函数搜获隔根区间
###################################################################################
def search(f,a,h,n):
#%功能：找到发f(x)在区间[a,+∞)上所有隔根区间
#%输入：f(x):所求方程函数；[a,+∞):有根区间；h:步长；n:所需要区间个数
#%输出：隔根区间[c,d] 
    c=np.empty((n,1))
    d=np.empty((n,1))
    k=0
    while k<=n-1:
        if f(a)*f(a+h)<=0:
            c[k]=a
            d[k]=a+h
            k=k+1
        a=a+h
    return c,d    


#############################################################################
###牛顿迭代法及其修改形式
##############################################################################
def newton(fname,dfname,x0,tol,N,m):
#
# 输入：初值x0,最大迭代步数N，误差限tol，m=1为牛顿迭代法，m>1为修改的牛顿迭代法
# 输出：近似根y，迭代次数k    
    y=x0
    x0=y+2*tol
    k=0
    while np.abs(x0-y)>tol and k<N:
        k=k+1
        x0=y
        y=x0-m*fname(x0)/dfname(x0)
        
    if k==N:
        print("warning")
        
    return y,k





##############################################################################
###求解一维特征值 
##############################################################################
def eigen_value_solution(eta,L,var,Num_Root):
#% 输入：eta:相关长度   L：区域长度   var:方差   Num_Root: 前N个实根
#% 输出：Lamda：特征值  w0：对应特征方程正实根   
    w0=np.empty((Num_Root,1))
    lamda=np.empty((Num_Root,1))
    cumulate_lamda=np.empty((Num_Root,1))

    ##############################################################################
    ##定义方程形式
    #########################################################################
    def ff(x):
        ff=(eta**2*x**2-1)*np.sin(x*L)-2*eta*x*np.cos(x*L)
        return ff
    
    ##############################################################################
    ##定义方程导数形式
    #########################################################################
    def dff(x):
        dff=(2*eta**2*x-1)*np.sin(x*L)+(eta**2*x**2-1)*np.cos(x*L)*L-2*eta*np.cos(x*L)+2*eta*x*np.sin(x*L)*L
        return dff
    
    
    
    ##用函数搜索隔根区间
    c,d=search(ff,0.00001,0.00001,Num_Root)
    w00=(c+d)/2
    
   ##%用牛顿法精确求解
    for i in range(Num_Root):
       w0[i],k= newton(ff,dff,w00[i],1e-8,10000,1)
        
    
    ## 根据特征方程正实根，计算特征值λ（Lamda） %%%%
    for flag in range(Num_Root):
        lamda[flag]=2*eta*var/(eta**2*w0[flag]**2+1)
        if flag==0:
            cumulate_lamda[flag]=lamda[flag]
        else:
            cumulate_lamda[flag]=lamda[flag]+cumulate_lamda[flag-1]
        
    return lamda,w0,cumulate_lamda
    
    
def sort_lamda(lamda_x,w0_x,lamda_y,w0_y,domain,var,weight):
#  Sort_Lamda 二维特征值组合并排序
#  输入 Lamda_x，w0_x:x方向特征值以及对应特征方程实根   Lamda_y,w0_y:y方向特征值以及对应特征方程实根
#       Domain：矩形域范围  var：方差
#       N_X,N_Y:X,Y方向特征值个数
#  返回 lamda:按递减顺序排列的二维特征值
#       w_x,w_y:特征值对应特征方程在不同方向上的正实根
#       n：特征值截断个数，权重weight, cum_lamda:特征根累计值
    n_x=len(w0_x)
    n_y=len(w0_y)
    num=n_x*n_y
    lamda_2d=np.zeros((num,1))
    flag=0
    lamda_index=list()
    for i in range(n_x):
        for j in range(n_y):
            lamda_2d[flag]=lamda_x[i]*lamda_y[j]/var
#            print(lamda_2d)
            lam_ind=[lamda_2d[flag],i,j]
#            print(lam_ind)
            
            lamda_index.append(lam_ind)
#            print(lamda_index)
            flag=flag+1
    
    lamda_index_sorted=sorted(lamda_index, key = lambda x: x[0], reverse=True)
    
    sum_lamda=np.zeros((num,1))
    lamda_all=np.zeros((num,1))
    w_x_all=np.zeros((num,1))
    w_y_all=np.zeros((num,1))
#    sum_lamda[0]=lamda_index_sorted[0][0]
    
    lab=1
    
    for k in range(num):
        lamda_all[k]=lamda_index_sorted[k][0]
        w_x_all[k]=w0_x[lamda_index_sorted[k][1]]
        w_y_all[k]=w0_y[lamda_index_sorted[k][2]]
        
#        print(w_x_all)
        if k==0:
            sum_lamda[k]=lamda_index_sorted[k][0]
        else:
            sum_lamda[k]=sum_lamda[k-1]+lamda_index_sorted[k][0]
            
        if lab and sum_lamda[k]/domain/var>=weight:
            n=k+1
#            print(n)
            lab=0 
#    print(k)
#    print(num)
            
    fig, ax1 = plt.subplots()
    ax1.plot(range(num),lamda_all/domain/var)
    
#    ax1.set_xlim([1,n_eigen])
#    plt.legend()
    ax1.set_xlabel('n')
    ax1.set_ylabel('Lamda 2D / (Domain*Var)')  
    plt.title('Series of Engenvalues in 2 Demensions')
    
    
    fig, ax2 = plt.subplots()
    ax2.plot(range(num),sum_lamda/domain/var)
    
#    ax1.set_xlim([1,n_eigen])
#    plt.legend()
    ax2.set_xlabel('n')
    ax2.set_ylabel('cumulate Lamda/ (Domain*Var)')  
    plt.title('Finite Sums')
    
    
    
#    print(n)
    cum_lamda=np.zeros((n,1))
    lamda=np.zeros((n,1))
    w_x=np.zeros((n,1))
    w_y=np.zeros((n,1))    
    
    
    
    for kk in range(n):
        lamda[kk]=lamda_all[kk]
        w_x[kk]=w_x_all[kk]
        w_y[kk]=w_y_all[kk]
        cum_lamda[kk]=sum_lamda[kk]
      



  
  
    return lamda,w_x,w_y,n,cum_lamda
  
  
   


#############################################################################
####计算特征值对应的特征函数值    
#############################################
def eigen_func(n,w,eta,L,x):
    
#输入：   n:特征值截断个数  w：特征方程正实根  eta:相关长度    L:区域长度   x:位置
#输出：   f:特征值对应的特征函数值
    f=np.empty((n,1))
    for i in range(n):
        f[i]=(eta*w[i]*np.cos(w[i]*x)+np.sin(w[i]*x))/np.sqrt((eta**2*w[i]**2+1)*L/2+eta)
    
    return f
    









#############################################################################################
#############################################################################################
#############################################################################################
#KL展开应用
    


##################################
###参数设置
######################################

#渗透率场设置
mean_logk=0
var1=1.0

L_x= 1020    #区域长度
L_y= 1020
eta=408   #相关长度

nx=51     #网格个数
ny=51
nt=50      #时间步数
L_t=10     #时间总长
domain=L_x*L_y
weight=0.8

Ss=0.0001


x=np.arange(1,52,1)
x=x*20
y=np.arange(1,52,1)
y=y*20
t=np.linspace(0.2,10,50)


h_boun1_0=202
h_boun2_0=200

#h_boun1_0=1
#h_boun2_0=0


#########################################################################
#设备设置
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

#################################################
###Data Processing
#################################################
bigx=100
L_x=L_x/bigx
L_y= L_y/bigx
eta=eta/bigx
domain=L_x*L_y
x=x/bigx
y=y/bigx
Ss=Ss*bigx*bigx

#################################################
#h的无量纲化
h_boun1=(h_boun1_0-h_boun2_0)/(h_boun1_0-h_boun2_0)
h_boun2=(h_boun2_0-h_boun2_0)/(h_boun1_0-h_boun2_0)

###########################################
###计算所需特征值个数
#########################################
n_eigen=50

lamda_x,w_x0,cumulate_lamda_x=eigen_value_solution(eta,L_x,var1,n_eigen)

fig, ax1 = plt.subplots()
ax1.plot(range(1,n_eigen+1),lamda_x/L_x,label='eta=408, lamda_x/L')

lamda_y,w_y0,cumulate_lamda_y=eigen_value_solution(eta,L_y,var1,n_eigen)
ax1.plot(range(1,n_eigen+1),lamda_y/L_y,label='eta=408, lamda_y/L')
ax1.set_xlim([1,n_eigen])
plt.legend()
ax1.set_xlabel('n')
ax1.set_ylabel('lamda/L')



#n_eigen=60
#lamda1,w1,cumulate_lamda1=eigen_value_solution(eta1,L,var1,n_eigen)
fig, ax = plt.subplots()
ax.plot(range(1,n_eigen+1),cumulate_lamda_x/L_x,label='eta=408, sum_lamda_x/L')

#lamda2,w2,cumulate_lamda2=eigen_value_solution(eta2,L,var1,n_eigen)
ax.plot(range(1,n_eigen+1),cumulate_lamda_y/L_y,label='eta=408, sum_lamda_y/L')
ax.set_xlim([1,n_eigen])
plt.legend()
ax.set_xlabel('n')
ax.set_ylabel('sum_lamda/L')

############################################################
#二维特征值计算，混合，排序，截断
lamda_xy,w_x,w_y,n,cum_lamda=sort_lamda(lamda_x,w_x0,lamda_y,w_y0,domain,var1,weight)



#########################################################
#根据weight获取所需计算特征值个数,并计算特征值以及特征函数值
#################################################
n_eigen=n

fn_x=[]
fn_y=[]




for i_x in range(nx):
    f_x=eigen_func(n_eigen,w_x,eta,L_x,x[i_x])
    fn_x.append([f_x,x[i_x]])
    
for i_y in range(ny):
    f_y=eigen_func(n_eigen,w_y,eta,L_y,y[i_y])
    fn_y.append([f_y,y[i_y]])






#########################################################
#生成随机数组，生成渗透率场实现
#################################################
seed_n=38



np.random.seed(seed_n)
n_logk=1  #渗透率场实现个数



num_epoch=2000

N_h=10




kesi=np.empty((n_logk,n_eigen))   #随机数数组
logk=np.empty((nx,ny))       #渗透率场数组


for i_logk in range(n_logk):
    kesi[i_logk,:]=np.random.randn(n_eigen)   #随机数数组
    
    #由随机数计算渗透率场
    for i_x in range(nx):
        for i_y in range(ny):
            logk[i_y,i_x]=mean_logk
    #            logk[i_logk,i_x,i_y]=logk[i_logk,i_x,i_y]+np.sum(np.sqrt(lamda_xy)*f_x*f_y*kesi[i_logk,:])
            for i_eigen in range(n_eigen):
                logk[i_y,i_x]=logk[i_y,i_x]+np.sqrt(lamda_xy[i_eigen])*fn_x[i_x][0][i_eigen]*fn_y[i_y][0][i_eigen]*kesi[i_logk,i_eigen]
#                if i_x==36 and i_y==22 and i_eigen==19:
#                    sys.exit(0)





#渗透率场对数转化
k=np.exp(logk)

#sys.exit(0)

#数据空间定义
hh=np.empty((nt,nx,ny))

#####################################################################################################
#渗透率场写入程序并进行模拟
########################################################################################################


#修改工作目录
path = PROJECT_ROOT

# 查看当前工作目录
retval = os.getcwd()
print ("当前工作目录为 %s" % retval)

# 修改当前工作目录
os.chdir( path )

# 查看修改后的工作目录
retval = os.getcwd()

print ("目录修改成功 %s" % retval)

for i_k in range(n_logk):
    #渗透率数据写入
    
    #1 数组转化为字符串
#    str_line='       '
    str_line_all=[]
    for i_x in range(nx):
        str_line='       '
        for i_y in range(ny):
            if k[i_x,i_y]<10:
                str_k='%.7f'%k[i_x,i_y]
            else:
                str_k='%.6f'%k[i_x,i_y]
#            str_k='%.7f'%k[i_k,i_x,i_y]
            str_line=str_line+str_k
            if i_y<ny-1:
                str_line=str_line+'       '
        str_line_all.append(str_line)
          
    #2 渗透率字符串数据写入 
    f_write=open("transmissivity_new.dat",'w')   
    for i_x in range(nx):
        f_write.write(str_line_all[i_x]+'\n')
    f_write.close()
    
    #3 重命名渗透率文件
    old_name='transmissivity.dat'
    old=str(i_k)
    new_name='transmissivity'+old+'.dat'

    os.rename(old_name,new_name)
    
    old_name='transmissivity_new.dat'
    new_name='transmissivity.dat'
    os.rename(old_name,new_name)

    
    #运行modflow
    run_modflow()

    
    #读取观测结果
    f_read = open("final_head.dat")  
    new_observation_name='observation_k='+str(i_k+1)+'.dat'
    f_write=open(new_observation_name,'w')          
    line = f_read.readline() 
    label0=line[-21:-1]         
    while line:
#        print (line) 
        l_end=line[-21:-1]
#        print(l_end)
        if operator.ne(l_end,label0):
            f_write.write(line)
        line = f_read.readline()
    f_read.close()
    f_write.close()
    
    
    #观测结果写入矩阵
    f_read = open(new_observation_name)  
         
    line = f_read.readline() 
    num_in_line=re.findall(r'\-?\d+\.?\d*', line)
#    num_in_line=re.findall(r'\d+\.?\d*', line)
    n_x=len(num_in_line)
    ii=0       
    while line:
#        print (line)
        for i_x in range(n_x):
            line_array=np.array(num_in_line).astype(float)
            hh[ii,i_x,:]=line_array
            line = f_read.readline()
            num_in_line=re.findall(r'\-?\d+\.?\d*', line)
#            num_in_line=re.findall(r'\d+\.?\d*', line)
        ii=ii+1
        
   
    f_read.close()
    #删除文件transmissivity, observation
    os.remove('transmissivity'+old+'.dat')
    os.remove( new_observation_name)

    
#sys.exit(0)    



########################################################################
#数据变换

#################################################
###Data Processing
#################################################
#x=x/100
#y=y/100
#hh=hh*50

#Ss=1









########################################################################
#定义数据空间
    

xx=np.empty((nt,nx,ny))
yy=np.empty((nt,nx,ny))
tt=np.empty((nt,nx,ny))
kk=np.empty((nt,nx,ny))








#X, Y = np.meshgrid(x,y)
Y,T,X = np.meshgrid(y,t,x)

xx=X
yy=Y
tt=T
for i_t in range(nt):
    kk[i_t,:,:]=k[:,:]
                
#########################################################################
#提取训练数据
t_train=10

H_col=hh[0,:,:].flatten()[:,None]
T_col=tt[0,:,:].flatten()[:,None]
X_col=xx[0,:,:].flatten()[:,None]
Y_col=yy[0,:,:].flatten()[:,None]
K_col=kk[0,:,:].flatten()[:,None]

TXYK = np.hstack((T_col,X_col,Y_col,K_col))

TXY_all=np.hstack((T_col,X_col,Y_col))
H_all=H_col

idx = np.random.choice(TXYK.shape[0], N_h, replace=False)
TXYK_train =TXYK[idx,:]
H_train = H_col[idx,:]  
 
    
for i in range(1,t_train):
    H_col=hh[i,:,:].flatten()[:,None]
    T_col=tt[i,:,:].flatten()[:,None]
    X_col=xx[i,:,:].flatten()[:,None]
    Y_col=yy[i,:,:].flatten()[:,None]
    K_col=kk[i,:,:].flatten()[:,None]


    TXYK = np.hstack((T_col,X_col,Y_col,K_col))
    
    
    txy_all=np.hstack((T_col,X_col,Y_col))
    h_all=H_col
    
    TXY_all=np.vstack((TXY_all,txy_all))
    H_all=np.vstack((H_all,h_all))

    idx = np.random.choice(TXYK.shape[0], N_h, replace=False)
    txyk_train =TXYK[idx,:]
    h_train = H_col[idx,:]

    TXYK_train =np.vstack((TXYK_train,txyk_train))
    H_train = np.vstack((H_train,h_train))

TXY_train=TXYK_train[:,0:3]
n_train0=len(H_train) 

H_train=(H_train-h_boun2_0)/(h_boun1_0-h_boun2_0) 

############################################################################
##提取边界数据
#X_boun_col=xx[:,:,0].flatten()[:,None]
#Y_boun_col=yy[:,:,0].flatten()[:,None]
#T_boun_col=tt[:,:,0].flatten()[:,None]
#H_boun_col=hh[:,:,0].flatten()[:,None]
#
#
#
#
#TXY_boun = np.hstack((T_boun_col,X_boun_col,Y_boun_col))   
#H_boun=H_boun_col
#
#
#TXY_boun_train=TXY_boun
#H_boun_train=H_boun
#
#
#TXY_boun_train = torch.from_numpy(TXY_boun_train)
#TXY_boun_train = TXY_boun_train.type(torch.FloatTensor)
#TXY_boun_train = TXY_boun_train.to(device)
#
#H_boun_train = torch.from_numpy(H_boun_train)
#H_boun_train = H_boun_train.type(torch.FloatTensor)
#H_boun_train = H_boun_train.to(device)
#
#
#
#
#############################################################################
##提取边界数据2
##
#X_boun2_col=xx[:,:,nx-1].flatten()[:,None]
#Y_boun2_col=yy[:,:,nx-1].flatten()[:,None]
#T_boun2_col=tt[:,:,nx-1].flatten()[:,None]
#H_boun2_col=hh[:,:,nx-1].flatten()[:,None]
#
#
#
#
#TXY_boun2 = np.hstack((T_boun2_col,X_boun2_col,Y_boun2_col))   
#H_boun2=H_boun2_col
#
#
#
#TXY_boun2_train=TXY_boun2
#H_boun2_train=H_boun2
#
#
#TXY_boun2_train = torch.from_numpy(TXY_boun2_train)
#TXY_boun2_train = TXY_boun2_train.type(torch.FloatTensor)
#TXY_boun2_train = TXY_boun2_train.to(device)
#
#H_boun2_train = torch.from_numpy(H_boun2_train)
#H_boun2_train = H_boun2_train.type(torch.FloatTensor)
#H_boun2_train = H_boun2_train.to(device)
#
#
#







############################################################################
#提取边界数据
N_boun1=10000

X_boun_col=x[0]*np.ones((N_boun1,1))
Y_boun_col=y[0]+(y[50]-y[0])*lhs(1, N_boun1)
T_boun_col=t[0]+(t[49]-t[0])*lhs(1, N_boun1)

#H_boun_col=hh[0,0,0]*np.ones((N_boun1,1))
H_boun_col=h_boun1*np.ones((N_boun1,1))

TXY_boun = np.hstack((T_boun_col,X_boun_col,Y_boun_col))   
H_boun=H_boun_col


TXY_boun_train=TXY_boun
H_boun_train=H_boun


TXY_boun_train = torch.from_numpy(TXY_boun_train)
TXY_boun_train = TXY_boun_train.type(torch.FloatTensor)
TXY_boun_train = TXY_boun_train.to(device)

H_boun_train = torch.from_numpy(H_boun_train)
H_boun_train = H_boun_train.type(torch.FloatTensor)
H_boun_train = H_boun_train.to(device)



#提取边界数据2
N_boun2=10000
X_boun2_col=x[nx-1]*np.ones((N_boun2,1))
Y_boun2_col=y[0]+(y[50]-y[0])*lhs(1, N_boun2)
T_boun2_col=t[0]+(t[49]-t[0])*lhs(1, N_boun2)

#H_boun2_col=hh[0,0,nx-1]*np.ones((N_boun2,1))
H_boun2_col=h_boun2*np.ones((N_boun2,1))

TXY_boun2 = np.hstack((T_boun2_col,X_boun2_col,Y_boun2_col))   
H_boun2=H_boun2_col


TXY_boun2_train=TXY_boun2
H_boun2_train=H_boun2


TXY_boun2_train = torch.from_numpy(TXY_boun2_train)
TXY_boun2_train = TXY_boun2_train.type(torch.FloatTensor)
TXY_boun2_train = TXY_boun2_train.to(device)

H_boun2_train = torch.from_numpy(H_boun2_train)
H_boun2_train = H_boun2_train.type(torch.FloatTensor)
H_boun2_train = H_boun2_train.to(device)



#提取初始条件数据
N_ic=5000
X_ic_col=x[1]+(x[50]-y[1])*lhs(1, N_ic)
Y_ic_col=y[0]+(y[50]-y[0])*lhs(1, N_ic)
T_ic_col=np.zeros((N_ic,1))

#H_ic_col=hh[0,0,nx-1]*np.ones((N_ic,1))
H_ic_col=h_boun2*np.ones((N_ic,1))

TXY_ic = np.hstack((T_ic_col,X_ic_col,Y_ic_col))   
H_ic=H_ic_col


TXY_ic_train=TXY_ic
H_ic_train=H_ic


TXY_ic_train = torch.from_numpy(TXY_ic_train)
TXY_ic_train = TXY_ic_train.type(torch.FloatTensor)
TXY_ic_train = TXY_ic_train.to(device)

H_ic_train = torch.from_numpy(H_ic_train)
H_ic_train = H_ic_train.type(torch.FloatTensor)
H_ic_train = H_ic_train.to(device)


#提取初始条件数据2
N_ic2=5000
X_ic2_col=x[0]*np.ones((N_ic2,1))
Y_ic2_col=y[0]+(y[50]-y[0])*lhs(1, N_ic2)
T_ic2_col=np.zeros((N_ic2,1))

#H_ic2_col=hh[0,0,0]*np.ones((N_ic2,1))
H_ic2_col=h_boun1*np.ones((N_ic2,1))

TXY_ic2 = np.hstack((T_ic2_col,X_ic2_col,Y_ic2_col))   
H_ic2=H_ic2_col


TXY_ic2_train=TXY_ic2
H_ic2_train=H_ic2


TXY_ic2_train = torch.from_numpy(TXY_ic2_train)
TXY_ic2_train = TXY_ic2_train.type(torch.FloatTensor)
TXY_ic2_train = TXY_ic2_train.to(device)

H_ic2_train = torch.from_numpy(H_ic2_train)
H_ic2_train = H_ic2_train.type(torch.FloatTensor)
H_ic2_train = H_ic2_train.to(device)


############################################################################
#提取无流边界数据
N_noflow1=10000

X_noflow1_col=x[0]+(x[50]-x[0])*lhs(1, N_noflow1)
Y_noflow1_col=y[0]*np.ones((N_noflow1,1))
T_noflow1_col=t[0]+(t[49]-t[0])*lhs(1, N_noflow1)

TXY_noflow1 = np.hstack((T_noflow1_col,X_noflow1_col,Y_noflow1_col))   


#TXY_noflow1_train = torch.from_numpy(TXY_noflow1_train)
#TXY_noflow1_train = TXY_noflow1_train.type(torch.FloatTensor)
#TXY_noflow1_train = TXY_noflow1_train.to(device)



#提取无流边界数据2
N_noflow2=10000
X_noflow2_col=x[0]+(x[50]-x[0])*lhs(1, N_noflow2)
Y_noflow2_col=y[50]*np.ones((N_noflow2,1))
T_noflow2_col=t[0]+(t[49]-t[0])*lhs(1, N_noflow2)

TXY_noflow2 = np.hstack((T_noflow2_col,X_noflow2_col,Y_noflow2_col))   


TXY_noflow=np.vstack((TXY_noflow1,TXY_noflow2))


TXY_noflow = torch.from_numpy(TXY_noflow)
TXY_noflow = TXY_noflow.type(torch.FloatTensor)
TXY_noflow = TXY_noflow.to(device)


TXY_noflow= Variable(TXY_noflow, requires_grad=True)





#########################################################################
#提取配点数据
#提取配点数据
#Mf=1
#Nf=Mf*t_train*N_h


#Nf=36000-n_train0
#Mf=int(Nf/n_train0)
Nf=36000
#Mf=math.ceil(Nf/n_train0)-1
#T_all=TXY_all[:,0:1]
#X_all=TXY_all[:,1:2]
#Y_all=TXY_all[:,2:3]
#
#idx_t = np.random.choice(TXY_all.shape[0], Nf, replace=False)
#idx_x = np.random.choice(TXY_all.shape[0], Nf, replace=False)
#idx_y = np.random.choice(TXY_all.shape[0], Nf, replace=False)
#
#Tf=T_all[idx_t,:]
#Xf=X_all[idx_x,:]
#Yf=Y_all[idx_y,:]
#
#TXY_f_train=np.hstack((Tf,Xf,Yf))


lb=np.array([t.min(),x.min(),y.min()])
ub=np.array([t.max(),x.max(),y.max()])
TXY_f_train=lb + (ub-lb)*lhs(3, Nf)
  
#TXY_f_train=np.vstack((TXY_train,TXY_f_train))
n_colloc=np.shape(TXY_f_train)[0]


#######################################################################
#定义网络
#建立模型


#设置保留小数位数
torch.set_printoptions(precision=7, threshold=None, edgeitems=None, linewidth=None, profile=None)


#定义神经网络
Net_pinn=Sequential(
    Linear(3,50),
#    torch.nn.BatchNorm1d(30, momentum=0.5),
    Softplus(beta=1, threshold=20),
    Linear(50,50),
#    torch.nn.BatchNorm1d(30, momentum=0.5),
    Softplus(beta=1, threshold=20),
    Linear(50,50),
#    torch.nn.BatchNorm1d(30, momentum=0.5),
    Softplus(beta=1, threshold=20),
    Linear(50, 50),
#    torch.nn.BatchNorm1d(30, momentum=0.5),
    Softplus(beta=1, threshold=20),
    Linear(50, 50),
#    torch.nn.BatchNorm1d(30, momentum=0.5),
    Softplus(beta=1, threshold=20),
    Linear(50, 50),
#    torch.nn.BatchNorm1d(30, momentum=0.5),
    Softplus(beta=1, threshold=20),
    Linear(50, 50),
#    torch.nn.BatchNorm1d(30, momentum=0.5),
    Softplus(beta=1, threshold=20),
    Linear(50, 1),
)


#############################################
#网络参数初始化
def init_weights(m):
    if type(m) == Linear:
        torch.nn.init.xavier_uniform(m.weight)
        m.bias.data.fill_(0.01)


Net_pinn.apply(init_weights)





kesi = torch.from_numpy(kesi)
kesi = kesi.type(torch.FloatTensor)

#TXYK_train = torch.from_numpy(TXYK_train)
#TXYK_train=TXYK_train.type(torch.FloatTensor)

TXY_train = torch.from_numpy(TXY_train)
TXY_train=TXY_train.type(torch.FloatTensor)

TXY_f_train = torch.from_numpy(TXY_f_train)
TXY_f_train=TXY_f_train.type(torch.FloatTensor)




#H_all = torch.from_numpy(H_all)
#H_all=H_all.type(torch.FloatTensor)

H_train = torch.from_numpy(H_train)
H_train=H_train.type(torch.FloatTensor)
#H_train=Variable(H_train)

#TXY_kesi_K_all = torch.from_numpy(TXY_kesi_K_all)
#TXY_kesi_K_all = TXY_kesi_K_all.type(torch.FloatTensor)
#TXY_kesi_K_all=Variable(TXY_kesi_K_all)


#K_train = torch.from_numpy(K_train)
#K_train = K_train.type(torch.FloatTensor)
#K_train = Variable(K_train)





##############################################################################
#渗透率计算函数
def k2(kesi,f_x,f_y,mean_logk,lamda):
   
    
#    print(f_x*f_y)
#    print(torch.sqrt(lamda)*kesi)
    
#    print((torch.sqrt(lamda)*kesi)*f_x*f_y)
#    sys.exit(0)
    logk=mean_logk+torch.sum(torch.sqrt(lamda)*kesi*f_x*f_y,1)
#    print(logk)
    kk=torch.exp(logk)
    return kk

#############################################################################
####计算特征值对应的特征函数值    
#############################################
def eigen_func2(n,w,eta,L,x):
    
#输入：   n:特征值截断个数  w：特征方程正实根  eta:相关长度    L:区域长度   x:位置
#输出：   f:特征值对应的特征函数值
    f=torch.empty((n,len(x)))
    for i in range(n):
        
        f[i,:]=(eta*w[i]*torch.cos(w[i]*x)+torch.sin(w[i]*x))/torch.sqrt((eta**2*w[i]**2+1)*L/2+eta)
    
    return f

w_x_tf = torch.from_numpy(w_x)
w_x_tf = w_x_tf.type(torch.FloatTensor)

w_y_tf = torch.from_numpy(w_y)
w_y_tf = w_y_tf.type(torch.FloatTensor)

lamda_xy_tf = torch.from_numpy(lamda_xy)
lamda_xy_tf = lamda_xy_tf.type(torch.FloatTensor)

x_tf=TXY_f_train[:,1]
y_tf=TXY_f_train[:,2]

x_tf= Variable(x_tf, requires_grad=True)
y_tf= Variable(y_tf, requires_grad=True)


fx_train=eigen_func2(n_eigen,w_x_tf,eta,L_x,x_tf)
fy_train=eigen_func2(n_eigen,w_y_tf,eta,L_y,y_tf)

k_train=k2(kesi,fx_train.transpose(0,1),fy_train.transpose(0,1),mean_logk,lamda_xy_tf.transpose(0,1))
#k_train=k2(TXY_kesi_K_train[:,3:23],fx_train.transpose(0,1),fy_train.transpose(0,1),mean_logk,lamda_xy_tf.transpose(0,1))


#k_x = torch.autograd.grad(outputs=k_train.sum(), inputs=x_tf, \
#                          create_graph=True,allow_unused=True)[0].view(Nf+t_train*N_h, 1).detach()
#
#k_y = torch.autograd.grad(outputs=k_train.sum(), inputs=y_tf, \
#                          create_graph=True,allow_unused=True)[0].view(Nf+t_train*N_h, 1).detach()

k_x = torch.autograd.grad(outputs=k_train.sum(), inputs=x_tf, \
                          create_graph=True,allow_unused=True)[0].view(Nf, 1).detach()

k_y = torch.autograd.grad(outputs=k_train.sum(), inputs=y_tf, \
                          create_graph=True,allow_unused=True)[0].view(Nf, 1).detach()





k_train=k_train.detach().numpy().reshape(Nf,1)


TXYK_kxky_f_train =np.hstack((TXY_f_train,k_train,k_x,k_y))



TXYK_kxky_f_train = torch.from_numpy(TXYK_kxky_f_train)
TXYK_kxky_f_train = TXYK_kxky_f_train.type(torch.FloatTensor)
#TXYK_kxky_train = Variable(TXYK_kxky_train, requires_grad=True)




#TXYK_train= Variable(TXYK_train, requires_grad=True)




#K_train=TXYK_train[:,-1:]





    
#定义loss数组
loss_pinn_set=[]
f1_set=[]
f2_set=[]  
f3_set=[]
f4_set=[]  
f5_set=[]
f6_set=[]


start_time = time.time()  








Net_pinn=Net_pinn.to(device)

# 定义神经网络优化器
optimizer2=torch.optim.Adam([
    {'params': Net_pinn.parameters()},
])


##############################################################################
#训练数据分批处理


BATCH_SIZE = 1000      # 批训练的数据个数

# 先转换成 torch 能识别的 Dataset
#torch_dataset = Data.TensorDataset(TXY_kesi_K_train, H_train)
torch_dataset = Data.TensorDataset(TXY_train, H_train)

# 把 dataset 放入 DataLoader
loader = Data.DataLoader(
    dataset=torch_dataset,      # torch TensorDataset format
    batch_size=BATCH_SIZE,      # mini batch size
    shuffle=False,               # 要不要打乱数据 (打乱比较好)
    num_workers=0,              # 多线程来读数据
)








#f_batch_n=n_train0/BATCH_SIZE
N_batch=math.ceil(n_train0/BATCH_SIZE)
BATCH_SIZE2=math.ceil(n_colloc/N_batch )
TXYK_kxky_f_train_set=[]


##############################################################################
############先2后3，可能是关键？配点重复使用####################################
#改成2效果依旧很好，不是主要问题################################################
#############################################################################
for i_batch in range(int(N_batch)):
    TXYK_kxky_f_train_set.append(TXYK_kxky_f_train[BATCH_SIZE*i_batch:BATCH_SIZE*(i_batch+1),:])








#BATCH_SIZE = 36000      # 批训练的数据个数
#
#N_batch=math.ceil(n_colloc/BATCH_SIZE )
#
#TXY_kesi_K_kxky_f_train_set=[]
#
#
#TXYK_kxky_f_train_set=[]
#for i_batch in range(N_batch):
#    TXYK_kxky_f_train_set.append(TXYK_kxky_f_train[BATCH_SIZE*i_batch:BATCH_SIZE*(i_batch+1),:])
#
#
#







start_time = time.time()  

###########################################################################
###分批训练
for epoch in range(num_epoch):   # 训练所有!整套!数据 3 次
    
    for ite, (batch_x, batch_y) in enumerate(loader):  # 每一步 loader 释放一小批数据用来学习
#    for ite in range(N_batch):    
        batch_x= Variable(batch_x, requires_grad=True)
        batch_y= Variable(batch_y)
        batch_x=batch_x.to(device)
        batch_y=batch_y.to(device)
        
        batch_xf=TXYK_kxky_f_train_set[ite]
        batch_xf=Variable(batch_xf,requires_grad=True)
        batch_xf=batch_xf.to(device)
        
        batch_x2= batch_xf[:,0:3]
        
        K=batch_xf[:,-3:-2]
        n_train=len(K)
        k_x_=batch_xf[:,-2:-1]
        k_y_=batch_xf[:,-1:]     
            

        optimizer2.zero_grad()
        prediction=Net_pinn(batch_x)
        prediction_f=Net_pinn(batch_x2)
        boun_pred=Net_pinn(TXY_boun_train)
        boun2_pred=Net_pinn(TXY_boun2_train)
        noflow_pred=Net_pinn(TXY_noflow)
        
        ic_pred=Net_pinn(TXY_ic_train)
        ic2_pred=Net_pinn(TXY_ic2_train)
        
        H_grad = torch.autograd.grad(outputs=prediction_f.sum(), inputs=batch_x2, create_graph=True)[0]

        H_noflow_grad = torch.autograd.grad(outputs=noflow_pred.sum(), inputs=TXY_noflow, create_graph=True)[0]
        Hy_noflow=H_noflow_grad[:,2:3].contiguous()
        
        Ht = H_grad[:, 0].contiguous().view(n_train, 1)
        Hx = H_grad[:, 1].contiguous().view(n_train, 1)
        Hy = H_grad[:, 2].contiguous().view(n_train, 1)
        Hxx=torch.autograd.grad(outputs=Hx.sum(), inputs=batch_x2,\
                                create_graph=True)[0][:,1].contiguous().view(n_train, 1)
        Hyy=torch.autograd.grad(outputs=Hy.sum(), inputs=batch_x2,\
                                create_graph=True)[0][:,2].contiguous().view(n_train, 1)
        f1=torch.pow((prediction-batch_y),2).mean()
        f2=torch.pow((Ss*Ht-K*Hxx-K*Hyy-k_x_*Hx-k_y_*Hy)*10,2).mean()
        f3=torch.pow((boun_pred-H_boun_train),2).mean()+torch.pow((boun2_pred-H_boun2_train),2).mean()

        f4=torch.pow(F.relu(prediction_f-1),2).mean()
        f5=torch.pow(F.relu(-prediction_f),2).mean()
        f6=torch.pow((ic_pred-H_ic_train),2).mean()+torch.pow((ic2_pred-H_ic2_train),2).mean()
        f7=torch.pow(Hy_noflow*10,2).mean()
        loss=f1+f2+f3+f4+f5+f6+f7
#        loss=f1+f2+f3
        loss.backward()
        optimizer2.step()
        
        loss=loss.data
        f6=f6.data
        f1=f1.data
        f2=f2.data
        f3=f3.data
        f4=f4.data
        f5=f5.data
        loss_pinn_set.append(loss)
        f6_set.append(f6)
        f1_set.append(f1)
        f2_set.append(f2)
        f3_set.append(f3)
        f4_set.append(f4)
        f5_set.append(f5)
        print('Epoch: ', epoch, '| Step: ', ite, '|loss: ',loss)



elapsed = time.time() - start_time                
print('Training time: %.4f' % (elapsed))

################################################################################
#切换工作目录
path = "results"

# 查看当前工作目录
now = os.getcwd()
#print ("当前工作目录为 %s" % now)

# 修改当前工作目录
result_dir = os.path.join(now, path)
os.makedirs(result_dir, exist_ok=True)
os.chdir(result_dir)

# 查看修改后的工作目录
new_path = os.getcwd()
#print ("目录修改成功 %s" % new_path)


torch.save(Net_pinn.state_dict(),'with_initial_tgnn_for_paper_N_logk=%d_epoch=%d_batchsize=%d_Nh=%d_N_colloc=%d_seed=%d.ckpt'%(n_logk,num_epoch,BATCH_SIZE,N_h,n_colloc,seed_n))

















plt.figure()     
plt.plot(range(len(loss_pinn_set)),loss_pinn_set)
plt.xlabel('Iteration')
plt.ylabel('loss')


plt.figure()   
plt.plot(range(len(f1_set)),f1_set)
plt.xlabel('Iteration')
plt.ylabel('f1_loss')

plt.figure()     
plt.plot(range(len(f2_set)),f2_set)      
plt.xlabel('Iteration')
plt.ylabel('f2_loss')    

plt.figure()     
plt.plot(range(len(f3_set)),f3_set)      
plt.xlabel('Iteration')
plt.ylabel('f3_loss')  

plt.figure()     
plt.plot(range(len(f4_set)),f4_set)      
plt.xlabel('Iteration')
plt.ylabel('f4_loss')  

plt.figure()     
plt.plot(range(len(f5_set)),f5_set)      
plt.xlabel('Iteration')
plt.ylabel('f5_loss')  

plt.figure()     
plt.plot(range(len(f6_set)),f6_set)      
plt.xlabel('Iteration')
plt.ylabel('f6_loss') 

##########################################
#    PINN predict
T_test_col=T.flatten()[:,None]
X_test_col=X.flatten()[:,None]
Y_test_col=Y.flatten()[:,None] 
TXY_all=np.hstack((T_test_col,X_test_col,Y_test_col)) 
TXY_all = torch.from_numpy(TXY_all)
TXY_all=TXY_all.type(torch.FloatTensor)
TXY_all= Variable(TXY_all, requires_grad=True)
TXY_all=TXY_all.to(device)

H_all=hh.flatten()[:,None]

h_pred_pinn = Net_pinn(TXY_all)
h_pred_pinn =h_pred_pinn.cpu()
h_pred_pinn=h_pred_pinn.data.numpy() 
h_pred_pinn=h_pred_pinn*(h_boun1_0-h_boun2_0)+h_boun2_0

TXY_all=TXY_all.cpu()
#TXY_all=TXY_all.data.numpy()

h_array_pred_pinn=h_pred_pinn.reshape(nt,nx,ny)


##############################################
#  calculate error
error_l2 = np.linalg.norm(hh.flatten()-h_array_pred_pinn.flatten(),2)/np.linalg.norm(hh.flatten(),2)
print('Error L2: %e' % (error_l2))


R2=1-np.sum((hh.flatten()-h_array_pred_pinn.flatten())**2)/np.sum((hh.flatten()-hh.flatten().mean())**2)
print('coefficient of determination  R2: %e' % (R2))




##########################################################
####Post Process for data #####
####  Just once  ##########
x=x*100
y=y*100



#######################################################
#     PINN plot


for i_t in range(4,nt,5):
    
    
    ####### Row 0: h(t,x) ##################   
    
    
    plt.figure(figsize=(3,3))
    
    mm1=plt.imshow(hh[i_t], interpolation='nearest', cmap='rainbow', 
                  extent=[x.min(), x.max(), y.min(),y.max()], 
                  origin='lower')
    
    
    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.title('Reference $H$ at time step %d'%(i_t+1),fontsize=10)
    plt.colorbar(mm1,fraction=0.046, pad=0.04)
    
    line = np.linspace(x.min(), x.max(), 2)[:,None]
    plt.plot(line, y[15]*np.ones((2,1)), 'w-', linewidth = 1)
    plt.plot(line, y[30]*np.ones((2,1)), 'w-', linewidth = 1)
    plt.plot(line, y[45]*np.ones((2,1)), 'w-', linewidth = 1) 
    

    
    
    
    ####### Row 1: pred h(t,x) ##################  
    
    plt.figure(figsize=(3,3))
    
    mm2=plt.imshow(h_array_pred_pinn[i_t], interpolation='nearest', cmap='rainbow', 
                  extent=[x.min(), x.max(), y.min(),y.max()], 
                  origin='lower')

    
    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.title('Predicted $H$ at time step %d'%(i_t+1),fontsize=10)
    plt.colorbar(mm2,fraction=0.046, pad=0.04)
    
    line = np.linspace(x.min(), x.max(), 2)[:,None]
    plt.plot(line, y[15]*np.ones((2,1)), 'w-', linewidth = 1)
    plt.plot(line, y[30]*np.ones((2,1)), 'w-', linewidth = 1)
    plt.plot(line, y[45]*np.ones((2,1)), 'w-', linewidth = 1) 
    
    
    
    
    
    ####### Row 2: u(t,x) slices ##################  
    plt.figure(figsize=(5,3.5))
    gs1 = gridspec.GridSpec(1, 3)
    gs1.update(top=-0.05, bottom=-0.5, left=0.1, right=0.9, wspace=0.6)
    
#    y_ticks = np.arange(0,1.2, 0.5)


    
    
    ax = plt.subplot(gs1[0, 0])
    ax.plot(x,hh[i_t,15,:], 'b-', linewidth = 2, label = 'Reference')       
    ax.plot(x,h_array_pred_pinn[i_t,15,:], 'r--', linewidth = 2, label = 'Prediction')
#    if i_t<t_train:
#        ax.plot(x,hh[i_t,15,:], 'deepskyblue',linestyle=':', linewidth = 1.5, label = 'Noise Ref')      
    ax.set_xlabel('$x$')
    ax.set_ylabel('$H$')    
    ax.set_title('$y = 320$', fontsize = 10)
#    ax.set_yticks(y_ticks)
#    ax.axis('square')
    ax.set_xlim([min(x)-0.1*max(x),max(x)+0.1*max(x)])
#    ax.set_ylim([80-0.1*hh.max(),hh.max()+0.1*hh.max()])
#    ax.set_ylim([hh.min()-0.1*hh.max(),hh.max()+0.1*hh.max()]) 
    
    ax = plt.subplot(gs1[0, 1])
    ax.plot(x,hh[i_t,30,:], 'b-', linewidth = 2, label = 'Reference')       
    ax.plot(x,h_array_pred_pinn[i_t,30,:], 'r--', linewidth = 2, label = 'Prediction')
#    if i_t<t_train:
#        ax.plot(x,hh[i_t,30,:], 'deepskyblue',linestyle=':', linewidth = 1.5, label = 'Noise Ref')      
    ax.set_xlabel('$x$')
    ax.set_ylabel('$H$')
#    ax.axis('square')
    ax.set_xlim([min(x)-0.1*max(x),max(x)+0.1*max(x)])
#    ax.set_ylim([80-0.1*hh.max(),hh.max()+0.1*hh.max()])
#    ax.set_ylim([hh.min()-0.1*hh.max(),hh.max()+0.1*hh.max()]) 
    ax.set_title('$y = 620$', fontsize = 10)
#    ax.set_yticks(y_ticks)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.35), ncol=5, frameon=False)
    
    ax = plt.subplot(gs1[0, 2])
    ax.plot(x,hh[i_t,45,:], 'b-', linewidth = 2, label = 'Reference')       
    ax.plot(x,h_array_pred_pinn[i_t,45,:], 'r--', linewidth = 2, label = 'Prediction')
#    if i_t<t_train:
#        ax.plot(x,hh[i_t,45,:], 'deepskyblue',linestyle=':', linewidth = 1.5, label = 'Noise Ref')      
    ax.set_xlabel('$x$')
    ax.set_ylabel('$H$')
#    ax.axis('square')
    ax.set_xlim([min(x)-0.1*max(x),max(x)+0.1*max(x)])
#    ax.set_ylim([80-0.1*hh.max(),hh.max()+0.1*hh.max()]) 
#    ax.set_ylim([hh.min()-0.1*hh.max(),hh.max()+0.1*hh.max()])  
    ax.set_title('$y = 920$', fontsize = 10)
#    ax.set_yticks(y_ticks)







    ######################################################################
    ############################# Plotting_2 #############################
    ######################################################################   
#结果展示    

idx2 = np.random.choice(range(H_all.shape[0]), 300, replace=False)




plt.figure(figsize=(5,5))
plt.scatter(H_all[idx2],h_pred_pinn[idx2],marker='o',c='',edgecolors='b')
plt.xlabel('Reference',fontsize=18)
plt.ylabel('Prediction',fontsize=18)
plt.title("Results Comparison for TgNN",fontsize=18)
plt.xlim(h_boun2_0-0.2,h_boun1_0+0.2)
plt.ylim(h_boun2_0-0.2,h_boun1_0+0.2)


    ######################################################################
    ############################# Plotting_3 #############################
    ######################################################################   
#绘制渗透率分布  


plt.figure(figsize=(3,3))

mm=plt.imshow(logk,origin='lower',cmap='jet',interpolation='nearest',aspect='equal',
           extent=[0, 51, 0,51])


plt.xlabel('$x$')
plt.ylabel('$y$')
plt.title("ln$K(x,y)$")
plt.xlim(0,51)
plt.ylim(0,51)
plt.colorbar(mm,fraction=0.046, pad=0.04)


my_x_ticks = np.arange(0,51, 10)
my_y_ticks = np.arange(0,51, 10)
plt.xticks(my_x_ticks)
plt.yticks(my_y_ticks)
























                   
