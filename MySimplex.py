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
            
            
             
            X_B=B_inv@self.upbound
            self.X_B=X_B                  # uodate Basic Variable Value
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
            pointer_basic[leaving_basic_index] = entering_basic_index
            C_B[leaving_basic_index]=C_slckadded[entering_basic_index]
        
        Z_optimal=C_B@X_B
        self.B=B
        Basic_Variable_Value=[f"X_{i+1}={x}" for i, x in zip(pointer_basic, X_B)]
        self.B_inv=B_inv
        self.C_B=C_B
        self.Row_0=Row_0
        self.pointer_basic=pointer_basic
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
        self.pointer_basic=InstanceSimplexMethod.pointer_basic
        self.upbound=InstanceSimplexMethod.upbound
        self.RHS=InstanceSimplexMethod.X_B
    
    
    def change_b_optimal(self, new_b: list[int]):
        self.new_b=np.array(new_b)
        
        
        while True:
            
            self.B_inv=np.linalg.inv(self.B)
            RHS=self.B_inv@self.new_b
            self.Row_0=np.concatenate([self.C_B@self.B_inv@self.A-self.coeff_obj, self.C_B@self.B_inv])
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
                        min_ratio=abs(self.Row_0[j] /x)
                        entering_basic_index_1=j
            if min_ratio==10**8:
                return "Feasible Bound is not Bouneded"
            self.B[:, leaving_basic_index_1]=self.A_original[:, entering_basic_index_1]
            self.C_B[leaving_basic_index_1]=self.C_slckadded[entering_basic_index_1]
            self.pointer_basic[leaving_basic_index_1] = entering_basic_index_1
            
        Basic_Variable_Value=[f"X_{i+1}={x}" for i, x in zip(self.pointer_basic, RHS)]
            
        return (self.C_B@self.B_inv@self.new_b, Basic_Variable_Value)
    
    def change_b_allowable_range(self):
        
        
        allowable_range=[]
        for i in range(len(self.RHS)):
            delta_b=np.array([np.linspace(0, 0, 10**5) for _ in self.RHS])
            delta_b[i]=np.linspace(-10**4, 10**4, 10**5)
            
            delta_RHS=self.B_inv@delta_b
            index=[0 for _ in self.RHS]
            for j in range(len(self.RHS)):
                if np.where(delta_RHS[j]>-self.RHS[j])[0][0]==0:
                    index[j]=-np.where(delta_RHS[j]>-self.RHS[j])[0][-1]
                else:
                    index[j]=np.where(delta_RHS[j]>-self.RHS[j])[0][0]
            
            max_x=0
            min_x=10**5
            for x in index:
                if x>0:
                    max_x=max(x, max_x)
                else:
                    min_x=min(abs(x), min_x)
            allowable_range.append((self.upbound[i]+delta_b[i][max_x],self.upbound[i]+delta_b[i][min_x]))
        return allowable_range

# def main():
# test LP problem
        

# if __name__ =="__main__":
#     main()