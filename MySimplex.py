# this script aims to build an efficient and readable simplex method.
# this version does not solve the degeneration issue, later commission will solve that.
# complete open-source script, welcome any refinement and iteration.
# this version can not solve any non standard form LP issues.
# Later Version will contain sensitive analysis.
# Only NUMPY lib is imported in this script
# NO AI ASSISTANCE
import numpy as np

class SimplexMethod():
    
    
    def __init__(self, c: list[float], A: list[list[float]], b: list[float]):
        self.coeff_obj=np.array(c)               #coeff_obj=coefficients of objective function
        self.coeff_csrt=np.array(A)              #coeff_csrt=coefficients of constraint function
        
        I_Matrix=np.array([[0 for _ in range(len(A))] for _ in range(len(A))])
        for i in range(len(A)):
            I_Matrix[i][i]=1
        self.initB=I_Matrix                      # initalized B is an unit Matrix, sizing with number of constraint function
    
        self.initcoeffslck=np.array([0]*len(A))      # initialized Row0 slack variable part.
        
        self.upbound=np.array(b)                      # b 
        self.A_original=np.hstack([A, self.initB])    # A with initial B
    
    
    def seek_optimal_solution(self):
        A=self.coeff_csrt
        
        pointer_basic=[len((A[0]))+i for i in range(len(A))]
        
        X_B=self.upbound
        B=self.initB
        
        C_slckadded=np.concatenate([self.coeff_obj, self.initcoeffslck])
        
        C_B=np.array([C_slckadded[x] for x in pointer_basic])
        
        while True:                                 # iteration
            
            
            B_inv=np.linalg.inv(B)                  # maintain inverse B
            
            
             
            X_B=B_inv@self.upbound                  # uodate Basic Variable Value
            Row_0=np.concatenate([C_B@B_inv@A-self.coeff_obj, C_B@B_inv])
            min_coeff=0
            for i, coeff in enumerate(Row_0):       # select entering basic variable
                
                if coeff<0:
                    if coeff<min_coeff:
                        entering_basic_index=i
                        min_coeff=coeff
            if min_coeff==0:
                break            
            A_slckadded=np.hstack([B_inv@A, B_inv])
            pivot_column=A_slckadded[:, entering_basic_index]
            
            Ratio_value_column=[X_B[i]/x for i, x in enumerate(pivot_column) ]
            Min_Ratio_value=10**8                   # select leaving basic variable
            for i, Ratio_value in enumerate(Ratio_value_column):
                
                if Ratio_value>0:
                    if Ratio_value<Min_Ratio_value:
                        leaving_basic_index=i
                        Min_Ratio_value=Ratio_value 
            if Min_Ratio_value==10**8:
                return "Feasible Region is Unbounded"            
                                                    # update B
            B[:, leaving_basic_index]=self.A_original[:, entering_basic_index]
                                                    # update C_B
            C_B[leaving_basic_index]=C_slckadded[entering_basic_index]
        
        Z_optimal=C_B@X_B
        self.B=B
        Basic_Variable_Value=X_B
        self.B_inv=B_inv
        self.C_B=C_B
        self.Row_0=Row_0
        return (Z_optimal, Basic_Variable_Value)

class SensitiveAnalysis():    
    def __init__(self, InstanceSimplexMethod):
        
        self.finaltable_Z=InstanceSimplexMethod.seek_optimal_solution()[0]
        self.finaltable_BV=InstanceSimplexMethod.seek_optimal_solution()[1]
        self.coeff_obj=InstanceSimplexMethod.coeff_obj
        self.B=InstanceSimplexMethod.B
        self.B_inv=InstanceSimplexMethod.B_inv
        self.C_B=InstanceSimplexMethod.C_B
        self.Row_0=InstanceSimplexMethod.Row_0
        self.A_original=InstanceSimplexMethod.A_original
        #set up
        self.C_slckadded=np.concatenate([InstanceSimplexMethod.coeff_obj, InstanceSimplexMethod.initcoeffslck])
        self.shadowprice=self.C_B@self.B_inv
        #shadowprice
        self.A=InstanceSimplexMethod.coeff_csrt
    def change_b(self, new_b: list[int]):
        self.new_b=np.array(new_b)
        
        
        while True:
            
            self.B_inv=np.linalg.inv(self.B)
            RHS=self.B_inv@self.new_b
            min_b=0
            for i, b in enumerate(RHS):
                if b<0:
                    if min_b>b:
                        leaving_basic_index_1=i
                        min_b=b
            if min_b==0:
                break
            A_slckadded=np.hstack([self.B_inv@self.A, self.B_inv])
            min_ratio=10**8
            for j, x in enumerate(A_slckadded[leaving_basic_index_1]):
                if x<0:
                    if abs(self.Row_0[j]/x)<min_ratio:
                        min_ratio=x
                        entering_basic_index_1=j
            if min_ratio==10**8:
                return "Feasible Bound is not Bouneded"
            self.B[:, leaving_basic_index_1]=self.A_original[:, entering_basic_index_1]
            self.C_B[leaving_basic_index_1]=self.C_slckadded[entering_basic_index_1]
            
            Row_0=np.concatenate([self.C_B@self.B_inv@self.A-self.coeff_obj, self.C_B@self.B_inv])
            
            
        return (self.C_B@self.B_inv@self.new_b, RHS)


def main():
    # ===== 测试用例：Wyndor =====
    # max Z = 3x1 + 5x2
    # s.t. x1 <= 4 ; 2x2 <= 12 ; 3x1 + 2x2 <= 18
    c = [3, 5]
    A = [[1, 0], [0, 2], [3, 2]]
    b = [4, 12, 18]

    # ---- 第 1 段：求解原问题 ----
    model = SimplexMethod(c, A, b)
    Z, xB = model.seek_optimal_solution()
    print("原问题 Z =", Z, "   (预期 36)")
    print("原问题基变量值 =", xB, "   (预期 [2 6 2])")
    print()

    # ---- 第 2 段：灵敏度分析，看影子价格 ----
    sa = SensitiveAnalysis(model)
    print("影子价格 =", sa.shadowprice, "   (预期 [0 1.5 1])")
    print()

    # ---- 第 3 段：change_b，把 b2 从 12 改成 24 ----
    new_Z, new_xB = sa.change_b([4, 24, 18])
    print("改 b 后 Z =", new_Z, "   (预期 45)")
    print("改 b 后基变量值 =", new_xB, "   (预期 [4 9 6])")



if __name__=="__main__":
    main()
         
