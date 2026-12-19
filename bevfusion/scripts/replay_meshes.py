"""Shared low-poly display meshes. These are category icons, not reconstructed surfaces."""
import math
import numpy as np
COLORS={'body':[181,188,198],'glass':[65,85,105],'tire':[49,55,65],'hub':[134,144,158],'lamp':[247,241,213],'rear':[160,66,61],'skin':[192,179,160],'clothes':[124,137,151],'cone':[226,154,67]}
class Mesh:
 def __init__(self):self.vertices=[];self.faces=[]
 def piece(self,vertices,faces,material='body'):
  vertices=np.asarray(vertices,dtype=float);center=vertices.mean(axis=0);offset=len(self.vertices);self.vertices.extend(vertices.tolist())
  for face in faces:
   ids=list(face);points=vertices[ids];normal=np.cross(points[1]-points[0],points[2]-points[0])
   if float(normal@(points.mean(axis=0)-center))<0:ids.reverse()
   for j in range(1,len(ids)-1):self.faces.append(dict(v=[offset+ids[0],offset+ids[j],offset+ids[j+1]],m=material))
 def box(self,x0,x1,y0,y1,z0,z1,material='body'):
  self.piece([[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]],[[0,1,2,3],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]],material)
 def cylinder(self,x,y,z,rx,ry,rz,material='tire',segments=8):
  vertices=[[x+side*rx,y+math.cos(i*math.tau/segments)*ry,z+math.sin(i*math.tau/segments)*rz] for side in [-1,1] for i in range(segments)]
  faces=[list(range(segments)),list(range(segments,segments*2))]
  faces += [[i,(i+1)%segments,(i+1)%segments+segments,i+segments] for i in range(segments)]
  self.piece(vertices,faces,material)
 def sphere(self,x,y,z,rx,ry,rz,material='skin'):
  vertices=[];rings=5;n=8
  for j in range(rings):
   phi=math.pi*j/(rings-1)
   for i in range(n):
    theta=math.tau*i/n;vertices.append([x+rx*math.sin(phi)*math.cos(theta),y+ry*math.sin(phi)*math.sin(theta),z+rz*math.cos(phi)])
  faces=[[j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i] for j in range(rings-1) for i in range(n)]
  self.piece(vertices,faces,material)
 def export(self):return dict(vertices=self.vertices,faces=self.faces)
def car():
 m=Mesh();plan=[[-.39,-.5],[.39,-.5],[.49,-.4],[.49,.36],[.39,.5],[-.39,.5],[-.49,.36],[-.49,-.4]]
 m.piece([[x,y,z] for z in [.16,.58] for x,y in plan],[list(range(8)),list(range(8,16))]+[[i,(i+1)%8,(i+1)%8+8,i+8] for i in range(8)])
 v=[[-.42,-.31,.58],[.42,-.31,.58],[.42,.29,.58],[-.42,.29,.58],[-.32,-.2,.96],[.32,-.2,.96],[.32,.12,.96],[-.32,.12,.96]]
 m.piece(v,[[4,5,6,7]])
 for f in [[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]:m.piece(v,[f],'glass')
 for x in [-.445,.445]:
  for y in [-.31,.31]:m.cylinder(x,y,.18,.055,.062,.18)
 for x in [-.35,.35]:
  m.box(x-.08,x+.08,.486,.503,.35,.43,'lamp');m.box(x-.08,x+.08,-.503,-.486,.36,.44,'rear')
 return m.export()
def large_vehicle(kind):
 m=Mesh()
 if kind=='bus':
  m.box(-.49,.49,-.49,.49,.12,.99);m.box(-.47,.47,.491,.503,.56,.88,'glass')
  for side in [-1,1]:
   for y in [-.34,-.17,0,.17,.34]:m.box(side*.494-.005,side*.494+.005,y-.065,y+.065,.57,.87,'glass')
 else:
  m.box(-.48,.48,-.49,.15,.18,1.);m.box(-.46,.46,.16,.49,.16,.77);m.box(-.4,.4,.491,.503,.43,.7,'glass')
 for x in [-.44,.44]:
  for y in [-.32,.32]:m.cylinder(x,y,.15,.055,.052,.15)
 return m.export()
def pedestrian():
 m=Mesh();m.sphere(0,0,.88,.22,.22,.115)
 m.box(-.29,.29,-.19,.2,.39,.77,'clothes')
 for x in [-.17,.17]:m.box(x-.095,x+.095,-.13,.14,.025,.4,'clothes');m.box(x-.10,x+.1,-.15,.26,.005,.065,'tire')
 for x in [-.39,.39]:m.box(x-.07,x+.07,-.1,.11,.4,.73,'clothes')
 return m.export()
def bicycle():
 m=Mesh()
 for y in [-.29,.29]:m.cylinder(0,y,.25,.08,.21,.25,segments=12)
 m.box(-.07,.07,-.3,.3,.29,.35,'clothes');m.box(-.05,.05,-.1,-.04,.32,.73,'clothes');m.box(-.27,.27,-.17,.02,.73,.78,'tire');m.box(-.04,.04,.24,.3,.32,.9,'clothes');m.box(-.4,.4,.26,.31,.88,.94,'tire')
 return m.export()
def cone():
 m=Mesh();m.box(-.49,.49,-.49,.49,0,.08,'cone');n=8;v=[[math.cos(i*math.tau/n)*r,math.sin(i*math.tau/n)*r,z] for r,z in [(.4,.08),(.06,1)] for i in range(n)]
 m.piece(v,[list(range(n)),list(range(n,2*n))]+[[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)],'cone');return m.export()
def templates():
 barrier=Mesh();barrier.box(-.49,.49,-.49,.49,0,1)
 return dict(car=car(),truck=large_vehicle('truck'),bus=large_vehicle('bus'),trailer=large_vehicle('truck'),construction_vehicle=large_vehicle('truck'),pedestrian=pedestrian(),bicycle=bicycle(),motorcycle=bicycle(),traffic_cone=cone(),barrier=barrier.export())
