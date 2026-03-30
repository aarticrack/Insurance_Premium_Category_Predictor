from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, computed_field
from typing import Literal,Optional,Annotated
import pickle
import pandas as pd

with open('model.pkl', 'rb')as f:
    model=pickle.load(f)
app=FastAPI()

tier_1_cities=["Mumbai","Delhi","Bangalore","Chennai","Kolkata", "Hyderabad","Pune"]
tier_2_cities=[
    "Jaipur",  "Chandigarh", "Indore","Lucknow","Patna","Ranchi","Visakhapatnam","Coimbatore"
    "Bhopal","Nagpur","Vadodara","Surat","Rajkot", "Jodhpur","Raipur","Amritsar", "Varanasi", "Agra", "Dehradun", "Mysore",
    "Jabalpur", "Guwahti", "Amritsar","Faridabad", "Ghaziabad","Jamshedpur", "Kochi","Siliguri","Nashik","Asansol","Guntur","Noida","Dhanbad","Allahabad","Udaipur","Aurangabad","HUbli","Gaya"
]

class UserInput(BaseModel):
    age:Annotated[int, Field(...,gt=0, lt=120, description='Age of the user')]
    weight:Annotated[float,Field(...,gt=0, description='weight of the user')]
    height:Annotated[float,Field(...,gt=0, description='height of the user')]
    income_lpa:Annotated[float,Field(...,gt=0,description='income of the user')]
    smoker:Annotated[bool, Field(...,description='Are u a smoker')]
    city:Annotated[str, Field(...,description='city of the user')]
    occupation:Annotated[Literal["Business_Owner","Teacher","Senior Executive","Student","Sales_Manager","Consultant","Artist","Lawyer","Developer","Director",   "Marketing"  "Consultant", "Manager",],Field(...,description='occupation of the user')]
     

    @computed_field
    @property
    def bmi(self)-> float:
        return self.weight/(self.height**2)
    
    @computed_field
    @property
    def age_group(self)->str:
        if self.age<25:
            return"young"
        elif self.age<45:
            return "adult"
        elif self.age<60:
            return "middle_age"
        else:
            return "senior"
        

    @computed_field
    @property
    def lifestyle_risk(self)->str:
        if self.smoker and self.bmi>30:
            return "high"
        elif self.smoker or self.bmi>27:
            return "medium"
        return "low"


    @computed_field
    @property
    def city_tier(self)->str:
        if self.city in tier_1_cities:
            return 1
        elif self.city in tier_2_cities:
            return 2
        else:
            return 3
        


@app.post('/predict')
def predict_premium(data:UserInput):
    try:
       

        input_df=pd.DataFrame([{

            'bmi':data.bmi,
            'age_group':data.age_group,
            'lifestyle_risk':data.lifestyle_risk,
            'city_tier':data.city_tier,
            'income_lpa':data.income_lpa,
            'occupation':data.occupation

        }])
        prediction= model.predict(input_df)[0]

        return JSONResponse(status_code=200, content={'predicted_category':str(prediction)})
    except Exception as e:
        return JSONResponse(status_code=500,content={"error":str(e)})


        

